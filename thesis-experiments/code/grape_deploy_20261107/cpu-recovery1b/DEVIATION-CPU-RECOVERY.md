# CPU recovery 1, 9 November 2026

Job 1939502 failed at import before creating deployment artifacts: the isolated NNCF environment has no cv2. This is a launcher/environment integration error, not a model failure. Training and all four exports passed and are reused unchanged.

Prepare calibration tensors in the existing OpenVINO environment (which has OpenCV/Pillow), preserving exact float32 inputs through uint8/255 with frame-by-frame bitwise checks. The NNCF environment reads a checked uint8 memmap and casts one frame at a time; no packages are installed or modified. All 256 predeclared training IDs and quantization settings are unchanged. Stored calibration buffers total about 1.57 GB. The failed deployment runtime and log remain intact; this version runs in deploy-runtime-recovery1b. Package recovery1 had Windows shell line endings, caught by bash -n before submission; it is preserved and recovery1b uses LF.
