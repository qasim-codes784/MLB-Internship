"""
Optional H.264 re-encode for files written by cv2.VideoWriter.

OpenCV's 'mp4v' codec is old and makes big files (a noisy 30 s clip can pass
100 MB, which GitHub rejects). If ffmpeg is installed, re-encode to H.264;
if it isn't, the mp4v file is kept as-is.
"""

import os
import shutil
import subprocess


def compress(path, crf=23):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    tmp = path + ".tmp.mp4"
    cmd = [ffmpeg, "-v", "error", "-y", "-i", path, "-c:v", "libx264",
           "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", tmp]
    if subprocess.run(cmd).returncode == 0:
        os.replace(tmp, path)
        return True
    if os.path.exists(tmp):
        os.remove(tmp)
    return False
