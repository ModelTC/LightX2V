"""Bind pictures to H3 subjects in first-appearance order, independently of the shot order."""

import re


def validate_reference_roles(request):
    roles = request.reference_roles
    if roles is not None and (len(roles) != len(request.image_path) or any(not role.strip() for role in roles)):
        raise ValueError("Supply one non-empty reference_roles entry per image in image_path order")
    subject_count = len({role.strip() for role in roles}) if roles else 1
    for direction in request.window_prompts or [request.prompt]:
        if direction.lstrip().startswith("subject_definitions:"):
            if roles:
                raise ValueError("Use either a complete H3 prompt or reference_roles with short directions")
            continue
        if not roles and len(request.image_path) > 1:
            raise ValueError("Multiple images require reference_roles or a complete H3 prompt with subject_definitions")
        for kind, index in re.findall(r"<(Subject|Picture) (\d+)>", direction):
            count = subject_count if kind == "Subject" else len(request.image_path)
            if not 1 <= int(index) <= count:
                raise ValueError(f"Undefined <{kind} {index}>. Expected {kind} numbers from 1 to {count}. Repeated roles share one subject.")


def compose_edit_prompt(direction, roles, *, remake, has_audio):
    direction = direction.strip()
    if direction.startswith("subject_definitions:"):
        return direction

    views = {}
    for index, role in enumerate(roles or ["the pictured subject"], 1):
        views.setdefault(role.strip(), []).append(f"<Picture {index}>")

    definitions = []
    retention = []
    for index, (role, pictures) in enumerate(views.items(), 1):
        subject = f"<Subject {index}>"
        source = " and ".join(pictures)
        if len(pictures) > 1:
            source = f"multiple views of the same subject in {source}"
        definitions.append(f"{subject} is {role} from {source}.")
        retention.append(f"{subject}: fully_preserved - Keep its appearance, proportions and identity across cuts.")

    if remake:
        task = "reference generation"
        summary = "Reshoot the concept of <Video 1> with the pictured subjects. Adapt the staging and action to them."
        definitions.append("<Video 1> supplies the storyboard, camera movement, transitions, visual effects and rhythm.")
        retention.append("<Video 1>: attribute_transfer - Borrow the shot design and timing. Rebuild the scene around the new subjects.")
    else:
        task = "video editing + reference generation"
        summary = "The target video is an edited version of <Video 1>. Replace only the specified elements."
        definitions.append("<Video 1> is the original footage being edited.")
        retention.append("<Video 1>: partially_preserved - Keep all untargeted details, motion, contacts, occlusions, framing, cuts and timing.")

    if has_audio:
        task += " + audio reuse"
        definitions.append("<Audio 1> is the synchronized soundtrack embedded in <Video 1>.")
        retention.append("<Audio 1>: fully_copy - Keep the complete track in sync.")
    if not direction.startswith("[Shot "):
        direction = "[Shot 1] " + direction

    return "\n\n".join(
        [
            "subject_definitions:\n" + "\n".join(definitions),
            f"summary:\n[{task}] {summary}",
            "retention_analysis:\n" + "\n".join(retention),
            "detailed_description:\n" + direction,
            "overall_soundscape:\n" + ("Keep the original sound in <Audio 1>." if has_audio else "Silent."),
            "non_diegetic_music:\n" + ("Retain any existing score in <Audio 1>." if has_audio else "None."),
        ]
    )
