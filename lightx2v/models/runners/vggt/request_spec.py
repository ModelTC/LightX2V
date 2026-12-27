from lightx2v.models.runners.request_args import COMMON, Argument, RequestSpec

STARTUP_ARGUMENTS = {
    "skyseg_model_path": Argument(help="Path to skyseg.onnx for sky filtering."),
}

SPECS = {
    "vggt": RequestSpec(
        {
            "recon": dict(
                COMMON,
                input_path=Argument(type=str | list[str], input_info_default="", help="Image file, image directory, or ordered list of image paths."),
                prediction_mode=Argument(input_info_default="Depthmap and Camera Branch", choices=["Pointmap Branch", "Depthmap and Camera Branch"], help="GLB reconstruction branch."),
                preprocess_mode=Argument(input_info_default="crop", choices=["crop", "pad", "square"], help="Image preprocessing mode."),
                query_points=Argument(type=list[list[float]] | list[list[list[float]]], help="Tracking queries [N,2] or [B,N,2] in preprocessed image pixel coordinates."),
                conf_thres=Argument(type=float, input_info_default=50.0, ge=0, le=100, help="Percentage of low-confidence points to filter from GLB."),
                filter_by_frames=Argument(input_info_default="all", help="GLB frame selection: all, an index, or index:filename."),
                mask_black_bg=Argument(type=bool, input_info_default=False, help="Filter black pixels from GLB."),
                mask_white_bg=Argument(type=bool, input_info_default=False, help="Filter white pixels from GLB."),
                show_cam=Argument(type=bool, input_info_default=True, help="Include camera meshes in GLB."),
                mask_sky=Argument(type=bool, input_info_default=False, help="Filter sky using the skyseg.onnx model loaded at startup."),
            )
        }
    )
}
