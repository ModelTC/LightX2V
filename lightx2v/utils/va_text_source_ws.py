"""Per-connection streamed dialogue for MiniMax-H3 RefA2AV."""

import re
import threading
from collections import deque

from lightx2v.models.networks.minimax_h3.packing import FPS, FRAMES_PER_CHUNK
from lightx2v.utils.va_reader_ws import WsAudioSource

_CHUNKS_PER_SEGMENT = 5
_CUTOFF = "<cutoff>"
_SENTENCE_END = frozenset("。！？.!?…")
_SENTENCE_SUFFIX = "。！？.!?…”’」』）】》〉)]}»›'\""
_TOKENS = re.compile(r"<cutoff>|[A-Za-z0-9]+|[" + re.escape(_SENTENCE_SUFFIX) + r"]+|\s+|.", re.DOTALL)
_DIALOGUE = re.compile(r"<d>\s*\[[^\]\r\n]+\]\s*\{text\}\s*</d>")
_DIALOGUE_END = re.compile(r"\{text\}\s*(?=</d>)")


class _TextStream:
    """Keep an ambiguous segment until more text or TextEnd resolves its ending."""

    def __init__(self):
        self.command_id = ""
        self.settings = ("", 11)
        self.segment_settings = self.settings
        self.parts = []
        self.units = 0
        self.seal = False
        self.word_start = None
        self.before_word_ended = False
        self.sentence_ended = False
        self.marker_prefix = ""
        self.last_sentence = None

    def _at_boundary(self):
        return self.units and (self.units == self.segment_settings[1] or self.seal)

    def _finish_segment(self, ready, cutoff):
        if self.units:
            template, rate = self.segment_settings
            text = "".join(self.parts)
            if cutoff:
                text = text.rstrip()
                if not text.endswith(_CUTOFF):
                    text += _CUTOFF
            # The prompt spans whole chunks; its final chunk may contain only partial speech.
            budget = _CHUNKS_PER_SEGMENT * self.units
            chunks = (budget + rate - 1) // rate
            durations = [min(rate, budget - j * rate) * FRAMES_PER_CHUNK / (rate * FPS) for j in range(chunks)]
            prompt = _DIALOGUE_END.sub(lambda _: text, template, count=1) if text.endswith(_CUTOFF) else template.replace("{text}", text)
            action = {"prompt": prompt, "command_id": self.command_id, "duration": chunks * FRAMES_PER_CHUNK / FPS, "valid_durations": durations}
            ready.append(action)
            if self.sentence_ended:
                self.last_sentence = (action, template, text)
        self.parts.clear()
        self.units = 0
        self.word_start = None
        self.seal = self.sentence_ended = False

    def _consume(self, text, ready):
        for match in _TOKENS.finditer(text):
            token = match.group()
            if self.last_sentence is not None:
                if token.isspace():
                    self.parts.append(token)
                    continue
                if token[0] in _SENTENCE_SUFFIX and not (self.parts and token[0] in ('"', "'")):
                    # A finished sentence is immediately playable. Punctuation
                    # arriving before it is taken still belongs to that dialogue.
                    action, template, spoken = self.last_sentence
                    if ready and ready[-1] is action:
                        spoken += "".join(self.parts) + token
                        action["prompt"] = template.replace("{text}", spoken)
                        self.last_sentence = (action, template, spoken)
                    self.parts.clear()
                    continue
                self.last_sentence = None
            word = token.isascii() and token.isalnum()
            if word and self.word_start is not None and self.seal:
                # New settings arrived inside one word ("squ" + "ad"). Move the
                # entire word to the new segment before finalizing the old text.
                token = "".join(self.parts[self.word_start :]) + token
                del self.parts[self.word_start :]
                self.units -= 1
                self.sentence_ended = self.before_word_ended
                self.word_start = None
            if token.isalnum():
                if not word or self.word_start is None:
                    if self._at_boundary():
                        self._finish_segment(ready, cutoff=not self.sentence_ended)
                    self.last_sentence = None
                    self.segment_settings = self.settings
                    self.seal = False
                    self.units += 1
                    if word:
                        self.word_start = len(self.parts)
                        self.before_word_ended = self.sentence_ended
                self.sentence_ended = False
            elif any(char in _SENTENCE_END for char in token):
                self.sentence_ended = True
            self.parts.append(token)
            if not word:
                self.word_start = None
            if self._at_boundary() and self.sentence_ended:
                self._finish_segment(ready, cutoff=False)

    def append(self, text, prompt_template, word_per_5chunk, command_id, ready):
        template, rate = self.settings
        if not self.command_id and (not command_id.strip() or not prompt_template):
            raise ValueError("First TextChunk requires command_id and prompt_template")
        if self.command_id and command_id and command_id != self.command_id:
            raise ValueError("TextChunk.command_id cannot change within a text stream")
        if prompt_template:
            if prompt_template.count("{text}") != 1 or not _DIALOGUE.search(prompt_template):
                raise ValueError("TextChunk.prompt_template must contain <d>[language] {text}</d> with one {text} placeholder")
            template = prompt_template
        if word_per_5chunk is not None:
            if word_per_5chunk <= 0:
                raise ValueError("TextChunk.word_per_5chunk must be positive")
            rate = word_per_5chunk
        if (template, rate) != self.settings:
            # Seal the old text. A trailing English word is resolved by the
            # next character, which may arrive after a metadata-only packet.
            self._consume(self.marker_prefix, ready)
            self.marker_prefix = ""
            self.settings = (template, rate)
            self.seal = bool(self.units)
            if self._at_boundary() and self.sentence_ended:
                self._finish_segment(ready, cutoff=False)
        self.command_id = command_id or self.command_id

        text = self.marker_prefix + text
        self.marker_prefix = ""
        # A literal <cutoff> is a model token, including when split across packets.
        tag_start = text.rfind("<", max(0, len(text) - len(_CUTOFF) + 1))
        if tag_start >= 0 and _CUTOFF.startswith(text[tag_start:]):
            self.marker_prefix = text[tag_start:]
            text = text[:tag_start]
        self._consume(text, ready)

    def finish(self, ready):
        self._consume(self.marker_prefix, ready)
        self._finish_segment(ready, cutoff=False)


class RefA2AVWsTextSource(WsAudioSource):
    """Queue dialogue at model-chunk boundaries and defer the manual action slot."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Shared with inherited control methods so interrupt and teardown are atomic.
        self._lock = threading.RLock()
        self._text_stream = None
        self._speech = deque()
        self._next_speech_chunk = 0
        self._interrupt = ""

    def on_text_start(self):
        with self._lock:
            if self._text_stream is not None:
                raise ValueError("TextStart requires TextEnd for the previous input stream")
            self._text_stream = _TextStream()

    def on_text_chunk(self, text, prompt_template="", word_per_5chunk=None, command_id=""):
        with self._lock:
            if self._text_stream is None:
                raise ValueError("TextChunk requires TextStart")
            self._text_stream.append(text, prompt_template, word_per_5chunk, command_id, self._speech)

    def on_text_end(self):
        with self._lock:
            if self._text_stream is None:
                raise ValueError("TextEnd requires TextStart")
            self._text_stream.finish(self._speech)
            self._text_stream = None

    def take_action_switch_at(self, chunk_index):
        with self._lock:
            if self._interrupt:
                action = self._interrupt
                self._interrupt = ""
                return action
            if chunk_index < self._next_speech_chunk:
                return ""
            if self._speech:
                action = self._speech.popleft()
                self._next_speech_chunk = chunk_index + len(action["valid_durations"])
                return action
            if self._text_stream is not None:
                return ""
            return super().take_action_switch()

    def _clear_speech(self):
        self._text_stream = None
        self._speech.clear()
        self._next_speech_chunk = 0

    def on_clear_audio(self, note="", command_id=""):
        with self._lock:
            self._clear_speech()
            self.action_switch = ""
            super().on_clear_audio(note, command_id)
            self._interrupt = self.action_switch
            self.action_switch = ""

    def stop(self):
        with self._lock:
            self._clear_speech()
            self._interrupt = self.action_switch = ""
            super().stop()
