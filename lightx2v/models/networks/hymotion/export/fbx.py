# Adapted from Tencent HY-Motion-1.0; see ../LICENSE.txt.
"""Export SMPL-H motion into the original textured FBX skeleton."""

from pathlib import Path

import numpy as np
import torch

from ..infer.geometry import angle_axis_to_rotation_matrix


def _collect_nodes(node):
    nodes = {node.GetName(): node}
    for index in range(node.GetChildCount()):
        nodes.update(_collect_nodes(node.GetChild(index)))
    return nodes


def _animate_channel(fbx, layer, component, axis, values, fps):
    curve = component.GetCurve(layer, axis, True)
    time = fbx.FbxTime()
    curve.KeyModifyBegin()
    for frame, value in enumerate(values):
        time.SetSecondDouble(frame * (1.0 / fps))
        index = curve.KeyAdd(time)[0]
        curve.KeySetValue(index, value)
        curve.KeySetInterpolation(index, fbx.FbxAnimCurveDef.EInterpolationType.eInterpolationConstant)
    curve.KeyModifyEnd()


def export_fbx(smpl, output, template, fps=30):
    import fbx
    from transforms3d.euler import mat2euler

    poses = torch.from_numpy(smpl["poses"]).float().reshape(len(smpl["poses"]), -1, 3)
    rotations = angle_axis_to_rotation_matrix(poses).numpy()
    translations = smpl["trans"] * 100
    manager = fbx.FbxManager.Create()
    settings = fbx.FbxIOSettings.Create(manager, fbx.IOSROOT)
    manager.SetIOSettings(settings)
    try:
        scene = fbx.FbxScene.Create(manager, "")
        importer = fbx.FbxImporter.Create(manager, "")
        try:
            if not importer.Initialize(str(template), -1, settings) or not importer.Import(scene):
                raise RuntimeError(importer.GetStatus().GetErrorString())
        finally:
            importer.Destroy()
        scene.GetGlobalSettings().SetTimeMode(fbx.FbxTime().ConvertFrameRateToTimeMode(fps))
        criteria = fbx.FbxCriteria.ObjectType(fbx.FbxAnimStack.ClassId)
        for index in range(scene.GetSrcObjectCount(criteria) - 1, -1, -1):
            scene.GetSrcObject(criteria, index).Destroy()
        stack = fbx.FbxAnimStack.Create(scene, "SMPLH_Animation")
        layer = fbx.FbxAnimLayer.Create(scene, "Base Layer")
        stack.AddMember(layer)
        nodes = _collect_nodes(scene.GetRootNode())
        root = None
        for joint, index in SMPLH_JOINT2NUM.items():
            if index >= rotations.shape[1]:
                continue
            node = nodes.get(joint)
            if node is None:
                node = nodes.get(SMPLH_TO_LOWERCASE_MAPPING[joint])
            if node is None:
                continue
            angles = np.asarray([np.rad2deg(mat2euler(matrix, axes="sxyz")) for matrix in rotations[:, index]])
            for channel, axis in enumerate("XYZ"):
                _animate_channel(fbx, layer, node.LclRotation, axis, angles[:, channel], fps)
            if index == 0:
                root = node
        if root is None:
            root = next((nodes[name] for name in ("Pelvis", "pelvis", "Hips", "hips", "Root", "root", "mixamorig:Hips") if name in nodes), None)
        if root is None:
            raise ValueError("The FBX template has no root joint for motion translation")
        initial = root.LclTranslation.Get()
        translated = np.asarray(translations + np.array([initial[0], initial[1], initial[2]]), dtype=np.float64)
        for channel, axis in enumerate("XYZ"):
            _animate_channel(fbx, layer, root.LclTranslation, axis, translated[:, channel], fps)
        for option in (fbx.EXP_FBX_EMBEDDED, fbx.EXP_FBX_MATERIAL, fbx.EXP_FBX_TEXTURE):
            settings.SetBoolProp(option, True)
        exporter = fbx.FbxExporter.Create(manager, "")
        try:
            if not exporter.Initialize(str(Path(output)), -1, settings) or not exporter.Export(scene):
                raise RuntimeError(exporter.GetStatus().GetErrorString())
        finally:
            exporter.Destroy()
    finally:
        manager.Destroy()


SMPLH_JOINT2NUM = {
    "Pelvis": 0,
    "L_Hip": 1,
    "R_Hip": 2,
    "Spine1": 3,
    "L_Knee": 4,
    "R_Knee": 5,
    "Spine2": 6,
    "L_Ankle": 7,
    "R_Ankle": 8,
    "Spine3": 9,
    "L_Foot": 10,
    "R_Foot": 11,
    "Neck": 12,
    "L_Collar": 13,
    "R_Collar": 14,
    "Head": 15,
    "L_Shoulder": 16,
    "R_Shoulder": 17,
    "L_Elbow": 18,
    "R_Elbow": 19,
    "L_Wrist": 20,
    "R_Wrist": 21,
    "L_Index1": 22,
    "L_Index2": 23,
    "L_Index3": 24,
    "L_Middle1": 25,
    "L_Middle2": 26,
    "L_Middle3": 27,
    "L_Pinky1": 28,
    "L_Pinky2": 29,
    "L_Pinky3": 30,
    "L_Ring1": 31,
    "L_Ring2": 32,
    "L_Ring3": 33,
    "L_Thumb1": 34,
    "L_Thumb2": 35,
    "L_Thumb3": 36,
    "R_Index1": 37,
    "R_Index2": 38,
    "R_Index3": 39,
    "R_Middle1": 40,
    "R_Middle2": 41,
    "R_Middle3": 42,
    "R_Pinky1": 43,
    "R_Pinky2": 44,
    "R_Pinky3": 45,
    "R_Ring1": 46,
    "R_Ring2": 47,
    "R_Ring3": 48,
    "R_Thumb1": 49,
    "R_Thumb2": 50,
    "R_Thumb3": 51,
}

SMPLH_TO_LOWERCASE_MAPPING = {
    "Pelvis": "pelvis",
    "L_Hip": "left_hip",
    "R_Hip": "right_hip",
    "Spine1": "spine1",
    "L_Knee": "left_knee",
    "R_Knee": "right_knee",
    "Spine2": "spine2",
    "L_Ankle": "left_ankle",
    "R_Ankle": "right_ankle",
    "Spine3": "spine3",
    "L_Foot": "left_foot",
    "R_Foot": "right_foot",
    "Neck": "neck",
    "L_Collar": "left_collar",
    "R_Collar": "right_collar",
    "Head": "head",
    "L_Shoulder": "left_shoulder",
    "R_Shoulder": "right_shoulder",
    "L_Elbow": "left_elbow",
    "R_Elbow": "right_elbow",
    "L_Wrist": "left_wrist",
    "R_Wrist": "right_wrist",
    "L_Index1": "left_index1",
    "L_Index2": "left_index2",
    "L_Index3": "left_index3",
    "L_Middle1": "left_middle1",
    "L_Middle2": "left_middle2",
    "L_Middle3": "left_middle3",
    "L_Pinky1": "left_pinky1",
    "L_Pinky2": "left_pinky2",
    "L_Pinky3": "left_pinky3",
    "L_Ring1": "left_ring1",
    "L_Ring2": "left_ring2",
    "L_Ring3": "left_ring3",
    "L_Thumb1": "left_thumb1",
    "L_Thumb2": "left_thumb2",
    "L_Thumb3": "left_thumb3",
    "R_Index1": "right_index1",
    "R_Index2": "right_index2",
    "R_Index3": "right_index3",
    "R_Middle1": "right_middle1",
    "R_Middle2": "right_middle2",
    "R_Middle3": "right_middle3",
    "R_Pinky1": "right_pinky1",
    "R_Pinky2": "right_pinky2",
    "R_Pinky3": "right_pinky3",
    "R_Ring1": "right_ring1",
    "R_Ring2": "right_ring2",
    "R_Ring3": "right_ring3",
    "R_Thumb1": "right_thumb1",
    "R_Thumb2": "right_thumb2",
    "R_Thumb3": "right_thumb3",
}
