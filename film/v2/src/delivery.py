"""Offline conform, two-pass AVC and checks on the decoded delivery."""

import json
import os
import shlex
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

FRAME_RATE = 60
SECONDS = 72
TOTAL = SECONDS * FRAME_RATE
OUTPUT = "limes_v2_1080p60.mp4"
FILTER = "settb=1/60,setpts=N,scale=in_range=full:out_range=limited:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
VIDEO = shlex.split("""-r:v 60 -fps_mode:v cfr -enc_time_base:v 1:60 -c:v libx264 -threads:v 7
    -pix_fmt yuv420p -preset slow -profile:v high -level:v 4.2 -refs 4 -g 120 -bf 4
    -x264-params aq-mode=3:aq-strength=0.86:deblock=-1,-1:qcomp=0.66:rc-lookahead=60
    -color_primaries bt709 -colorspace bt709 -color_trc bt709 -color_range tv
    -b:v 10000k -maxrate 30M -bufsize 40M""")


def inspect(path, details):
    command = ["ffprobe", "-v", "error", "-show_entries", details, "-of", "json", str(path)]
    return json.loads(subprocess.check_output(command))


def require(value, label):
    if not value:
        raise ValueError(label)


def conform(cache, clips):
    """Do not let the MKV millisecond time base set the final clock."""
    entries = ["ffconcat version 1.0"]
    read = 0
    for path in clips:
        _, begin, end, width = Path(path).stem.split("-")
        begin, end = int(begin), int(end)
        require(begin == read and end > begin and width == "1920" and path.is_file(), path)
        entries += ["file " + path.name, "duration %.9f" % ((end - begin) / FRAME_RATE)]
        read = end
    require(read == TOTAL, f"{read} frames of {TOTAL}")
    index = cache / "conform.ffconcat"
    index.write_text("\n".join(entries) + "\n")
    return index


def encode(work, clips, path):
    cache = work / "cache"
    track = work / "sound" / "Limes.wav"
    with wave.open(str(track)) as handle:
        require(
            (handle.getframerate(), handle.getnframes(), handle.getnchannels())
            == (48000, SECONDS * 48000, 2),
            "sound clock",
        )
    source = conform(cache, clips)
    base = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-y",
        "-loglevel",
        "warning",
        "-stats",
        "-stats_period",
        "6",
        "-filter_threads",
        "3",
        "-threads",
        "3",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        str(source),
    ]
    for mode in (1, 2):
        print(f"AVC {mode}/2", flush=True)
        cmd = base + ([] if mode == 1 else ["-i", str(track)])
        cmd += [
            "-map",
            "0:v:0",
            "-vf",
            FILTER,
            *VIDEO,
            "-pass",
            str(mode),
            "-passlogfile",
            str(cache / "stats"),
        ]
        if mode == 1:
            cmd += ["-an", "-f", "null", os.devnull]
        else:
            cmd += [
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "256k",
                "-movflags",
                "+faststart",
                "-video_track_timescale",
                "60000",
                "-metadata",
                "title=Limes",
                "-metadata",
                "comment=Unified Field–Barrier Control · v2",
                str(path),
            ]
        subprocess.run(cmd, check=True)
    return path


def verify(path, decode=True):
    records = inspect(
        path,
        "stream=index,codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,pix_fmt,color_space,color_transfer,color_primaries,color_range,nb_frames,start_time,duration,time_base,sample_rate,channels:format=duration,size",
    )
    video, audio = records["streams"]
    require(
        video["codec_name"] == "h264"
        and video["pix_fmt"] == "yuv420p"
        and (video["width"], video["height"]) == (1920, 1080),
        "video format",
    )
    require(
        video["color_range"] == "tv"
        and all(video[a] == "bt709" for a in ("color_space", "color_transfer", "color_primaries")),
        "Rec. 709",
    )
    require(
        int(video["nb_frames"]) == TOTAL
        and Fraction(video["r_frame_rate"]) == Fraction(video["avg_frame_rate"]) == FRAME_RATE,
        "video timing",
    )
    require(
        audio["codec_name"] == "aac" and audio["sample_rate"] == "48000" and audio["channels"] == 2,
        "audio format",
    )
    for track in (video, audio):
        require(
            float(track["start_time"]) == 0 and abs(float(track["duration"]) - SECONDS) < 1.0e-4, "duration"
        )
    require(abs(float(records["format"]["duration"]) - SECONDS) < 1.0e-4, "container")
    pts = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    )
    ticks = sorted(int(t) for t in pts.splitlines() if t)
    duration = Fraction(video["time_base"]) * FRAME_RATE
    require(
        len(ticks) == TOTAL and all(t * duration == i for i, t in enumerate(ticks)), "irregular timestamps"
    )
    if decode:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-nostdin",
                "-i",
                str(path),
                "-map",
                "0:v",
                "-map",
                "0:a",
                "-f",
                "null",
                os.devnull,
            ],
            check=True,
        )
    print(
        f"{path.name}   {TOTAL} frames / {FRAME_RATE} Hz   {SECONDS} s   {path.stat().st_size / 1.0e6:.2f} MB",
        flush=True,
    )
    return records
