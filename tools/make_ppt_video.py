#!/usr/bin/env python3
"""
Build Wan 2.1 PPT video v3.

Animation sequence
------------------
1. Axes + legend appear (0.6 s)
2. Lines drawn one-by-one: Base → Best-of-N → A&E → Ours (3 s draw + 1.5 s hold each).
   On completion a right-side "Name  avg%" label fades in.
3. k-by-k gap: for k=2..7, shade the column, show Ours/Base values and a
   double-headed arrow with the gap, hold 2 s.
4. Three Wan 2.1 video clips (2× res, 5 s each).

Output: wan21_ppt_v3.mp4  (1920×764, 16 fps, H.264)
        wan21_ppt_v3_snap.png  (last chart frame, for preview)
"""

import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# ---------------------------------------------------------------------------
REPO    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VID_DIR = os.path.join(REPO, "static/videos/carousel")
OUTPUT  = os.path.join(REPO, "wan21_ppt_v3.mp4")
SNAP    = os.path.join(REPO, "wan21_ppt_v3_snap.png")

CLIPS = [
    dict(file="fig1_wan281.mp4", prompt="a kite and a baseball bat",
         ours_only=["kite"], neither=[]),
    dict(file="fig1_wan318.mp4", prompt="a bus and a teddy bear and a pizza and broccoli",
         ours_only=["broccoli"], neither=[]),
    dict(file="fig6_wan52.mp4",  prompt="a donut and an umbrella and a sink",
         ours_only=["umbrella"], neither=[]),
]

# --- palette (PIL / video sections) ----------------------------------------
C_BOTH   = (59,  130, 246)
C_OURS_W = (239,  68,  68)
C_NEITR  = (217, 119,   6)
C_GRAY_T = (156, 163, 175)
C_BLACK  = ( 30,  30,  30)
C_ACCENT = ( 59, 111, 182)
C_BG     = (248, 249, 250)
C_RULE   = (200, 200, 200)

FONT_REG  = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"

# --- frame geometry --------------------------------------------------------
SCALE   = 2
VID_W   = 960 * SCALE   # 1920
TOP_H   = 96
BOT_H   = 116
FRAME_W = VID_W                    # 1920
FRAME_H = 1080                     # 16:9
VID_H   = FRAME_H - TOP_H - BOT_H # 868
FSIZE   = 34

FPS      = 16
MIN_SECS = 5

# ---------------------------------------------------------------------------
# Plot data: average all-objects det-all (%) across LTX-2, Wan 2.1, CogX-5B
# (source: results table in index.template.html)
# ---------------------------------------------------------------------------
K_VALS = [2, 3, 4, 5, 6, 7]

def _avg(*rows):
    return [round(sum(c)/len(c), 2) for c in zip(*rows)]

LW  = 2.5   # uniform line width
MS  = 11    # uniform marker size

PLOT_DATA = {
    'Base model': {
        'y': _avg([75.6, 60.3, 35.5, 26.3, 20.0, 12.1],
                  [80.6, 31.5, 24.3, 22.7,  1.6,  2.1],
                  [80.0, 54.1, 20.3, 13.4,  8.6,  6.5]),
        'color': '#9467bd', 'lw': LW, 'ls': '-', 'marker': 'o', 'ms': MS, 'z': 2,
    },
    'Best-of-N': {
        'y': _avg([88.6, 67.5, 49.4, 45.6, 30.4, 25.0],
                  [93.6, 59.5, 35.9, 28.2, 11.8, 13.2],
                  [92.4, 73.4, 40.5, 27.0, 21.1,  8.8]),
        'color': '#1f77b4', 'lw': LW, 'ls': '-', 'marker': 'o', 'ms': MS, 'z': 3,
    },
    'A&E': {
        'y': _avg([74.7, 52.6, 33.3, 27.8, 25.7, 12.5],
                  [83.1, 52.1, 47.6, 27.5, 11.1, 13.7],
                  [92.4, 69.7, 52.9, 49.3, 43.3, 28.8]),
        'color': '#ff7f0e', 'lw': LW, 'ls': '-', 'marker': 'o', 'ms': MS, 'z': 3,
    },
    'AttnSteer (ours)': {
        'y': _avg([95.0, 86.7, 84.4, 68.9, 65.7, 52.3],
                  [90.9, 72.4, 60.9, 54.9, 41.3, 39.3],
                  [94.9, 81.8, 64.4, 61.1, 57.1, 36.2]),
        'color': '#2ca02c', 'lw': LW, 'ls': '-', 'marker': 'o', 'ms': MS, 'z': 4,
    },
}
LINE_ORDER = ['Base model', 'Best-of-N', 'A&E', 'AttnSteer (ours)']
BASELINES  = ['Base model', 'Best-of-N', 'A&E']
OURS_NAME  = 'AttnSteer (ours)'

# right-label vertical nudges (data units) to avoid overlap at k=7
# Base≈6.9, Best-of-N≈15.7, A&E≈18.3, Ours≈42.6
LABEL_NUDGE = {
    'Base model':       0,
    'Best-of-N':       -3,
    'A&E':              3,
    'AttnSteer (ours)': 0,
}

# animation timing (40% faster than original design)
N_INTRO           =  6   # 0.375 s — axes appear
N_DRAW_BASELINES  = 22   # 1.375 s — draw 3 baselines together
N_DRAW_OURS       = 29   # 1.8 s — draw AttnSteer (ours)
N_HOLD_BASELINES  =  2   # 0.125 s — brief pause before ours draws
N_HOLD_OURS       = 14   # 0.875 s — hold after ours before k-comparison
N_K_APPEAR        =  7   # 0.44 s — column + dots appear, no arrow
N_K_ARROW         = 11   # 0.69 s — arrow grows
N_K_HOLD          = 19   # 1.19 s — full display hold with gap box
N_K_TRANS         =  5   # 0.31 s — span slides to next k

# ---------------------------------------------------------------------------

def ease(t):
    return t * t * (3 - 2 * t)

def partial_xy(k_vals, y_vals, k_max):
    xs, ys = [], []
    for i, (k, y) in enumerate(zip(k_vals, y_vals)):
        if k <= k_max:
            xs.append(k); ys.append(y)
        else:
            if i > 0:
                frac = (k_max - k_vals[i-1]) / (k - k_vals[i-1])
                xs.append(k_max)
                ys.append(y_vals[i-1] + frac * (y - y_vals[i-1]))
            break
    return xs, ys

def setup_ax(ax, fig):
    ax.set_facecolor('#f9fafb')
    fig.patch.set_facecolor('white')
    ax.grid(True, alpha=0.5, linewidth=1.0, color='#e5e7eb', zorder=0)
    ax.set_axisbelow(True)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.spines['left'].set_color('#d1d5db')
    ax.spines['bottom'].set_color('#d1d5db')
    ax.set_xlim(1.8, 7.5)
    ax.set_ylim(0, 102)
    ax.set_xticks(K_VALS)
    ax.set_xticklabels([str(k) for k in K_VALS])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel('Objects requested in prompt', fontsize=16, labelpad=4)
    ax.set_ylabel('Accuracy', fontsize=22, labelpad=12)
    ax.tick_params(labelsize=18)
    # Two-line title: large bold main + smaller subtitle
    ax.text(0.5, 1.13, 'Video models drop objects as prompts get crowded',
            transform=ax.transAxes, ha='center', va='bottom',
            fontsize=24, fontweight='bold', color='#1f2937')
    ax.text(0.5, 1.07, 'mean over Wan 2.1, LTX-2 and CogVideoX',
            transform=ax.transAxes, ha='center', va='bottom',
            fontsize=15, color='#6b7280')

def add_legend(ax):
    handles = [
        plt.Line2D([0],[0], color=PLOT_DATA[n]['color'], linewidth=PLOT_DATA[n]['lw'],
                   linestyle=PLOT_DATA[n]['ls'], marker=PLOT_DATA[n]['marker'],
                   markersize=PLOT_DATA[n]['ms'], label=n)
        for n in LINE_ORDER
    ]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.13),
              ncol=4, fontsize=18, frameon=False, handlelength=2.0,
              handleheight=1.2, columnspacing=1.5)

def draw_line(ax, name, xs, ys):
    d = PLOT_DATA[name]
    ax.plot(xs, ys, color=d['color'], linewidth=d['lw'], linestyle=d['ls'],
            marker=d['marker'], markersize=d['ms'], zorder=d['z'],
            solid_capstyle='round', solid_joinstyle='round')

def draw_right_label(ax, name):
    d      = PLOT_DATA[name]
    y0     = d['y'][-1] + LABEL_NUDGE[name]
    avg    = np.mean(d['y'])
    bold   = (name == 'AttnSteer (ours)')
    ax.text(7.55, y0, f"{name}   {avg:.1f}%",
            color=d['color'], fontsize=15, ha='left', va='center',
            fontweight='bold' if bold else 'normal', clip_on=False)

def to_frame(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    rgba = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    arr  = rgba[:,:,:3].copy()
    if arr.shape[1] != FRAME_W or arr.shape[0] != FRAME_H:
        arr = np.array(Image.fromarray(arr).resize((FRAME_W, FRAME_H), Image.LANCZOS))
    return arr

# ---------------------------------------------------------------------------

def make_plot_frames():
    DPI = 100
    fig = plt.figure(figsize=(FRAME_W/DPI, FRAME_H/DPI), dpi=DPI)
    ax  = fig.add_subplot(111)
    fig.subplots_adjust(left=0.08, right=0.78, top=0.84, bottom=0.21)

    frames  = []
    visible = {}   # name -> (xs, ys) once fully drawn

    def redraw_base(labels_to_show):
        ax.cla()
        setup_ax(ax, fig)
        add_legend(ax)
        for n, (xs, ys) in visible.items():
            draw_line(ax, n, xs, ys)
        for n in labels_to_show:
            draw_right_label(ax, n)

    # ---- 1. Intro --------------------------------------------------------------
    for _ in range(N_INTRO):
        redraw_base([])
        frames.append(to_frame(fig))

    # ---- 2a. Draw baselines (Base, Best-of-N, A&E) simultaneously --------------
    for fi in range(N_DRAW_BASELINES):
        t     = ease(fi / N_DRAW_BASELINES)
        k_max = K_VALS[0] + t * (K_VALS[-1] - K_VALS[0])
        redraw_base([])
        for name in BASELINES:
            xs, ys = partial_xy(K_VALS, PLOT_DATA[name]['y'], k_max)
            draw_line(ax, name, xs, ys)
        frames.append(to_frame(fig))

    for name in BASELINES:
        visible[name] = (list(K_VALS), list(PLOT_DATA[name]['y']))

    for _ in range(N_HOLD_BASELINES):
        redraw_base(BASELINES)
        frames.append(to_frame(fig))

    # ---- 2b. Draw AttnSteer (ours) last ----------------------------------------
    for fi in range(N_DRAW_OURS):
        t     = ease(fi / N_DRAW_OURS)
        k_max = K_VALS[0] + t * (K_VALS[-1] - K_VALS[0])
        redraw_base(BASELINES)
        xs, ys = partial_xy(K_VALS, PLOT_DATA[OURS_NAME]['y'], k_max)
        draw_line(ax, OURS_NAME, xs, ys)
        frames.append(to_frame(fig))

    visible[OURS_NAME] = (list(K_VALS), list(PLOT_DATA[OURS_NAME]['y']))

    for _ in range(N_HOLD_OURS):
        redraw_base(list(LINE_ORDER))
        frames.append(to_frame(fig))

    # ---- 3. k-by-k gap ---------------------------------------------------------
    def draw_k_state(k, show_dots=True, arrow_t=0.0, show_box=False,
                     span_center=None):
        ki     = K_VALS.index(k)
        base_y = PLOT_DATA['Base model']['y'][ki]
        ours_y = PLOT_DATA[OURS_NAME]['y'][ki]
        gap    = ours_y - base_y
        mid_y  = (base_y + ours_y) / 2

        ax.cla()
        setup_ax(ax, fig)
        add_legend(ax)
        for n in LINE_ORDER:
            draw_line(ax, n, K_VALS, PLOT_DATA[n]['y'])
        for n in LINE_ORDER:
            draw_right_label(ax, n)

        sc = span_center if span_center is not None else k
        ax.axvspan(sc - 0.45, sc + 0.45, alpha=0.13, color='#374151', zorder=1)

        if show_dots:
            ax.plot(k, ours_y, 'o', color=PLOT_DATA[OURS_NAME]['color'],
                    markersize=18, zorder=10, markeredgewidth=2.5,
                    markeredgecolor='white')
            ax.plot(k, base_y, 'o', color=PLOT_DATA['Base model']['color'],
                    markersize=16, zorder=10, markeredgewidth=2.5,
                    markeredgecolor='white')
            # ours value: above the ours dot (above arrow top)
            ax.text(k, ours_y + 2.5, f"{ours_y:.1f}%",
                    color=PLOT_DATA[OURS_NAME]['color'],
                    fontsize=15, ha='center', va='bottom', fontweight='bold')
            # base value: below the base dot (below arrow bottom)
            ax.text(k, base_y - 2.5, f"{base_y:.1f}%",
                    color=PLOT_DATA['Base model']['color'],
                    fontsize=14, ha='center', va='top')

            if arrow_t > 0:
                # arrow grows from midpoint outward; FancyArrowPatch gives reliable zorder
                arrow_bot = mid_y - arrow_t * (mid_y - base_y)
                arrow_top = mid_y + arrow_t * (ours_y - mid_y)
                arr = FancyArrowPatch(
                    posA=(k, arrow_bot), posB=(k, arrow_top),
                    arrowstyle='<->', color='#1f2937',
                    linewidth=2.5, mutation_scale=22,
                    zorder=11, transform=ax.transData,
                )
                ax.add_patch(arr)

            if show_box:
                ax.text(k, mid_y, f"+{gap:.1f}%",
                        color='#1f2937', fontsize=17, ha='center', va='center',
                        fontweight='bold', zorder=12,
                        bbox=dict(boxstyle='round,pad=0.35', facecolor='white',
                                  edgecolor='#9ca3af', alpha=0.95))

    for ki_idx, k in enumerate(K_VALS):
        # appear: column + dots + labels (no arrow)
        for _ in range(N_K_APPEAR):
            draw_k_state(k, show_dots=True, arrow_t=0.0, show_box=False)
            frames.append(to_frame(fig))

        # arrow grows from center outward
        for fi in range(N_K_ARROW):
            t = ease((fi + 1) / N_K_ARROW)
            draw_k_state(k, show_dots=True, arrow_t=t, show_box=False)
            frames.append(to_frame(fig))

        # hold with gap box above top dot
        for _ in range(N_K_HOLD):
            draw_k_state(k, show_dots=True, arrow_t=1.0, show_box=True)
            frames.append(to_frame(fig))

        # slide span to next k
        if ki_idx < len(K_VALS) - 1:
            k_next = K_VALS[ki_idx + 1]
            for fi in range(N_K_TRANS):
                t = ease(fi / N_K_TRANS)
                sc = k + t * (k_next - k)
                ax.cla()
                setup_ax(ax, fig)
                add_legend(ax)
                for n in LINE_ORDER:
                    draw_line(ax, n, K_VALS, PLOT_DATA[n]['y'])
                for n in LINE_ORDER:
                    draw_right_label(ax, n)
                ax.axvspan(sc - 0.45, sc + 0.45, alpha=0.13, color='#374151', zorder=1)
                frames.append(to_frame(fig))

    plt.close(fig)
    return frames

# ---------------------------------------------------------------------------
# Video section
# ---------------------------------------------------------------------------

def parse_prompt(prompt, ours_only, neither):
    ours_set = {o.lower() for o in ours_only}
    neit_set = {n.lower() for n in neither}
    segs = []
    for i, part in enumerate(prompt.strip().split(" and ")):
        part = part.strip()
        if   part.startswith("an "): article, noun = "an", part[3:]
        elif part.startswith("a "):  article, noun = "a",  part[2:]
        else:                        article, noun = "",   part
        if i:
            segs.append((" and ", C_GRAY_T, False))
        if article:
            segs.append((article + " ", C_GRAY_T, False))
        nl  = noun.lower()
        col = C_OURS_W if nl in ours_set else C_NEITR if nl in neit_set else C_BOTH
        segs.append((noun, col, True))
    return segs

def txt_sz(draw, text, font):
    bb = draw.textbbox((0,0), text, font=font)
    return bb[2]-bb[0], bb[3]-bb[1]

def make_header(fb):
    img  = Image.new("RGB", (FRAME_W, TOP_H), C_BG)
    d    = ImageDraw.Draw(img)
    half = FRAME_W // 2
    d.line([(half, 12), (half, TOP_H-12)], fill=C_RULE, width=2)
    t = "Base Model"
    tw, th = txt_sz(d, t, fb)
    d.text(((half-tw)//2, (TOP_H-th)//2), t, fill=C_BLACK, font=fb)
    parts = [("AttnSteer (", C_BLACK), ("ours", C_ACCENT), (")", C_BLACK)]
    total = sum(txt_sz(d, p, fb)[0] for p,_ in parts)
    x = half + (half-total)//2
    _, th = txt_sz(d, "Ag", fb)
    y = (TOP_H-th)//2
    for text, col in parts:
        tw, _ = txt_sz(d, text, fb)
        d.text((x, y), text, fill=col, font=fb)
        x += tw
    return np.array(img)

def make_footer(segs, fr, fb):
    img   = Image.new("RGB", (FRAME_W, BOT_H), C_BG)
    d     = ImageDraw.Draw(img)
    total = sum(txt_sz(d, t, fb if b else fr)[0] for t,_,b in segs)
    x     = (FRAME_W-total)//2
    _, th = txt_sz(d, "Ag", fb)
    y     = (BOT_H-th)//2
    for text, col, bold in segs:
        f  = fb if bold else fr
        tw, _ = txt_sz(d, text, f)
        d.text((x, y), text, fill=col, font=f)
        x += tw
    return np.array(img)

def read_frames(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,width,height",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    )
    tok = probe.stdout.strip().split(",")
    src_w, src_h = int(tok[0]), int(tok[1])
    fps_num, fps_den = map(int, tok[2].split("/"))
    fps = fps_num / fps_den
    # scale to fit width, preserve AR — no vertical padding (handled in build_clip_frames)
    s     = VID_W / src_w
    fit_w = VID_W
    fit_h = int(src_h * s) & ~1
    bg    = f"0x{C_BG[0]:02X}{C_BG[1]:02X}{C_BG[2]:02X}"
    vf    = f"scale={fit_w}:{fit_h}:flags=lanczos"
    proc = subprocess.Popen(
        ["ffmpeg", "-i", path, "-vf", vf,
         "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-loglevel", "quiet", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    raw  = proc.stdout.read()
    proc.wait()
    fsz = VID_W * fit_h * 3
    n   = len(raw) // fsz
    return [np.frombuffer(raw[i*fsz:(i+1)*fsz], dtype=np.uint8).reshape(fit_h, VID_W, 3)
            for i in range(n)], fps

def build_clip_frames(info):
    segs   = parse_prompt(info["prompt"], info["ours_only"], info["neither"])
    fr     = ImageFont.truetype(FONT_REG,  FSIZE)
    fb     = ImageFont.truetype(FONT_BOLD, FSIZE)
    header = make_header(fb)
    footer = make_footer(segs, fr, fb)
    src, fps = read_frames(os.path.join(VID_DIR, info["file"]))
    n_src  = len(src)
    n_out  = max(n_src, int(np.ceil(MIN_SECS * fps)))
    vid_h  = src[0].shape[0]
    # center header+video+footer block vertically; no padding between them
    block_h   = TOP_H + vid_h + BOT_H
    top_pad_h = (FRAME_H - block_h) // 2
    bot_pad_h = FRAME_H - block_h - top_pad_h
    top_bar = np.full((top_pad_h, FRAME_W, 3), C_BG, dtype=np.uint8)
    bot_bar = np.full((bot_pad_h, FRAME_W, 3), C_BG, dtype=np.uint8)
    return [np.vstack([top_bar, header, src[i%n_src], footer, bot_bar])
            for i in range(n_out)], fps

# ---------------------------------------------------------------------------

def main():
    print("Generating animated chart …")
    all_frames = make_plot_frames()
    print(f"  {len(all_frames)} chart frames")

    # save snapshot of last chart frame
    Image.fromarray(all_frames[-1]).save(SNAP)
    print(f"  snapshot → {SNAP}")

    for i, info in enumerate(CLIPS, 1):
        print(f"[{i}/{len(CLIPS)}] {info['prompt']}")
        frames, _ = build_clip_frames(info)
        all_frames.extend(frames)

    dur = len(all_frames) / FPS
    print(f"\n{len(all_frames)} total frames @ {FPS} fps = {dur:.1f} s  "
          f"({FRAME_W}×{FRAME_H} px)")
    print(f"Output: {OUTPUT}")

    proc = subprocess.Popen(
        ["ffmpeg", "-y",
         "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", f"{FRAME_W}x{FRAME_H}",
         "-framerate", str(FPS),
         "-i", "pipe:0",
         "-vcodec", "libx264", "-pix_fmt", "yuv420p",
         "-crf", "18", "-movflags", "+faststart",
         OUTPUT],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    for frame in all_frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed (code {proc.returncode})")
    print(f"Done — {os.path.getsize(OUTPUT)/1e6:.1f} MB")

if __name__ == "__main__":
    main()
