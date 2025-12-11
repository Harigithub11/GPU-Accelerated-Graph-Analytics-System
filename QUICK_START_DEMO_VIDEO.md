# 🚀 Quick Start: Create Your Demo Video in 4 Hours

This is your fast-track guide to creating the 2-minute demo video. Follow these steps in order.

---

## ⏱️ Time Breakdown
- **Preparation:** 30 minutes
- **Run Benchmarks:** 30 minutes
- **Generate Visuals:** 15 minutes
- **Record Screens:** 45 minutes
- **Video Editing:** 90 minutes
- **Export & Review:** 30 minutes
- **Total: ~4 hours**

---

## 📋 STEP 1: PREPARATION (30 minutes)

### Install Required Software:

1. **OBS Studio** (Screen Recording)
   - Download: https://obsproject.com/
   - Install with default settings
   - Test recording your terminal

2. **Python Packages** (Chart Generation)
   ```bash
   pip install matplotlib numpy pandas seaborn
   ```

3. **DaVinci Resolve** (Video Editing) - Optional
   - Download: https://www.blackmagicdesign.com/products/davinciresolve
   - Free version is sufficient
   - Alternative: Use Windows Video Editor (built-in)

### Prepare Your Project:

```bash
# Navigate to project
cd "C:\Hari\SRM\7th Sem\GPU\Project\graph-analytics\graph-analytics"

# Ensure everything compiles
# (Add your build commands here)

# Test one benchmark to make sure it works
# build\your_benchmark.exe datasets\large_graph_100k.txt
```

### Configure Terminal for Recording:

1. **Increase font size:** 16-18pt
2. **Use dark theme:** Better for video
3. **Full screen terminal:** Maximize window
4. **Clear command history:** Type `cls` (Windows) or `clear` (Linux)

---

## 📊 STEP 2: RUN BENCHMARKS & COLLECT DATA (30 minutes)

### Option A: Run Actual Benchmarks

If you have your benchmark executables ready:

```bash
# Run your benchmarks and save output
build\benchmark_bfs.exe datasets\large_graph_100k.txt > demo_results\bfs_results.txt
build\benchmark_sssp.exe datasets\large_graph_100k.txt > demo_results\sssp_results.txt
build\benchmark_cc.exe datasets\large_graph_100k.txt > demo_results\cc_results.txt
```

### Option B: Use Demo Script

Use the provided demo script for testing:

```bash
# Windows
quick_demo_run.bat

# Linux/Mac
chmod +x demo_terminal_display.sh
./demo_terminal_display.sh
```

### Collect Your Actual Performance Numbers:

Create a file `my_benchmark_data.txt` with your real results:

```
Algorithm: BFS
Graph Size: 100,000 vertices

CPU Baseline:    2847 ms
GPU Phase 1:     2156 ms  (1.32x)
GPU Phase 2:     1342 ms  (2.12x)
GPU Phase 3:      896 ms  (3.18x)

Algorithm: SSSP
Graph Size: 100,000 vertices

CPU Baseline:    4521 ms
GPU Phase 1:     3287 ms  (1.38x)
GPU Phase 2:     1984 ms  (2.28x)
GPU Phase 3:     1156 ms  (3.91x)

Algorithm: Connected Components
Graph Size: 100,000 vertices

CPU Baseline:    3124 ms
GPU Phase 1:     2435 ms  (1.28x)
GPU Phase 2:     1687 ms  (1.85x)
GPU Phase 3:     1023 ms  (3.05x)
```

---

## 🎨 STEP 3: GENERATE VISUALIZATIONS (15 minutes)

### Update the Visualization Script:

1. Open `demo_visualizations.py`
2. Find the `SAMPLE_DATA` dictionary (around line 10)
3. Replace with your actual benchmark data
4. Save the file

### Generate All Charts:

```bash
python demo_visualizations.py
```

**Output:** You should see:
```
✓ Created: demo_assets/optimization_journey.png
✓ Created: demo_assets/bfs_speedup_100k.png
✓ Created: demo_assets/bfs_before_after.png
✓ Created: demo_assets/sssp_speedup_100k.png
... (20+ files total)
```

### Verify Charts:

Open `demo_assets/` folder and check:
- All images are present
- Numbers are correct
- Charts are readable

---

## 🎬 STEP 4: RECORD TERMINAL SESSIONS (45 minutes)

### Setup OBS Studio:

1. **Open OBS Studio**
2. **Create New Scene:** "Terminal Demo"
3. **Add Source:**
   - Click "+" under Sources
   - Select "Window Capture"
   - Choose your terminal window
4. **Adjust Frame:**
   - Right-click source → Transform → Fit to Screen
5. **Settings:**
   - File → Settings → Output
   - Recording Format: MP4
   - Recording Quality: High Quality
   - Click OK

### Recording Checklist:

Record these 3 sessions (15 minutes each):

#### Recording 1: BFS Demo
```
1. Clear terminal
2. Start OBS recording (click "Start Recording")
3. Run BFS benchmark or display script
4. Wait for complete output
5. Pause 3 seconds
6. Stop recording (click "Stop Recording")
```

#### Recording 2: SSSP Demo
Same process, but run SSSP benchmark

#### Recording 3: Connected Components Demo
Same process, but run CC benchmark

### Tips:
- Do a test run before recording
- Keep mouse cursor away
- If you make a mistake, just record again
- OBS saves to Videos folder by default

---

## 🎞️ STEP 5: VIDEO EDITING (90 minutes)

### Quick Option: Windows Video Editor (60 minutes)

**Windows 10/11 Built-in:**

1. **Open Photos App** → Click "Video Editor"

2. **New Project:** Name it "GPU_Demo"

3. **Add Media:**
   - Add all terminal recordings
   - Add all charts from `demo_assets/`

4. **Build Timeline:**

   **Scene 1 (0-15 sec): Opening**
   - Add Text card: "GPU Graph Analytics"
   - Duration: 5 seconds
   - Add another text: "SRM University"
   - Duration: 5 seconds
   - Add `optimization_journey.png`
   - Duration: 5 seconds

   **Scene 2 (15-50 sec): BFS Demo**
   - Add BFS terminal recording
   - Trim to ~20 seconds
   - Add text overlay: "BFS - 100K Vertices"
   - Add `bfs_speedup_100k.png` as overlay (corner)

   **Scene 3 (50-1:10): SSSP Demo**
   - Add SSSP terminal recording
   - Trim to ~20 seconds
   - Add text overlay: "SSSP - 100K Vertices"
   - Add `sssp_speedup_100k.png` as overlay

   **Scene 4 (1:10-1:30): CC Demo**
   - Add CC terminal recording
   - Trim to ~20 seconds
   - Add text overlay: "Connected Components"
   - Add `cc_speedup_100k.png` as overlay

   **Scene 5 (1:30-1:50): Summary**
   - Add `summary_table.png`
   - Duration: 10 seconds
   - Add `scalability_chart.png`
   - Duration: 10 seconds

   **Scene 6 (1:50-2:00): Closing**
   - Add text card: "3.38x Average Speedup ✓"
   - Add your name
   - Duration: 10 seconds

5. **Add Text Overlays:**
   - Click "Text" for each clip
   - Add relevant titles
   - Use large, bold font

6. **Export:**
   - Click "Finish video"
   - Quality: High (1080p)
   - Export

### Advanced Option: DaVinci Resolve (90 minutes)

Follow detailed instructions in `VIDEO_PRODUCTION_GUIDE.md`

---

## 🎙️ STEP 6: ADD VOICEOVER (Optional, +30 minutes)

If you want narration:

1. **Record Audio:**
   - Use phone voice recorder or Audacity
   - Read from `DEMO_VIDEO_SCRIPT.md`
   - Record in quiet room

2. **Add to Video:**
   - Import audio into video editor
   - Place on audio track
   - Adjust volume so it's clear

3. **Background Music (Optional):**
   - Download from YouTube Audio Library
   - Add to video at low volume
   - Fade in/out at beginning/end

---

## 📤 STEP 7: EXPORT & REVIEW (30 minutes)

### Export Settings:

**Windows Video Editor:**
- Quality: High (1080p)
- Click "Export"
- Save as: `GPU_Demo_Final.mp4`

**DaVinci Resolve:**
- Go to Deliver tab
- Format: MP4, H.264
- Resolution: 1920x1080
- Quality: High
- Click "Add to Render Queue"
- Click "Start Render"

### Review Checklist:

Watch your video and check:
- [ ] All text is readable
- [ ] Audio is clear (if added)
- [ ] Video length is ~2 minutes
- [ ] All performance numbers are shown
- [ ] No awkward pauses or glitches
- [ ] Transitions are smooth
- [ ] Opening and closing are present

### If Issues Found:
- Go back to video editor
- Make corrections
- Export again

---

## ✅ DONE! Now You Have:

1. ✅ 2-minute demo video showing all algorithms
2. ✅ Performance charts and visualizations
3. ✅ Before/after comparisons
4. ✅ Professional presentation

---

## 📱 ULTRA-QUICK VERSION (90 minutes)

If you're really pressed for time:

### Minimal Video:

1. **Record ONE terminal session** showing all three algorithms (10 min)
2. **Take screenshots** of key results (5 min)
3. **Use Windows Video Editor:**
   - Add terminal video
   - Add 3-4 screenshots as overlays
   - Add text: "BFS: 3.18x", "SSSP: 3.91x", "CC: 3.05x"
   - Add opening and closing text cards
   - Export (60 min total editing)

This gives you a functional demo video in under 2 hours!

---

## 🆘 TROUBLESHOOTING

### "Python script not working"
```bash
# Install packages
pip install matplotlib numpy pandas seaborn

# If still fails, try
pip install --upgrade matplotlib numpy pandas seaborn
```

### "OBS not recording terminal"
- Try "Display Capture" instead of "Window Capture"
- Make sure terminal is visible when you add source

### "Video editor won't import my recordings"
- OBS saved as MKV? → File → Remux Recordings → Convert to MP4
- Then import the MP4 file

### "Video file too large"
- Re-export with lower bitrate
- Or use HandBrake to compress

### "Can't find my recordings"
- OBS default location: C:\Users\YourName\Videos
- Check OBS: File → Show Recordings

---

## 💡 PRO TIPS

1. **Test Everything First:** Do a practice run before actual recording

2. **Record Multiple Takes:** If first take isn't perfect, record again

3. **Use Larger Text:** Better too large than too small

4. **Keep It Simple:** Don't over-edit. Clean and simple looks professional.

5. **Watch Similar Videos:** Search YouTube for "GPU performance demo" for inspiration

6. **Get Feedback:** Show draft to a friend before submitting

7. **Save Project Files:** Keep your editor project files for future updates

---

## 📚 Reference Files Summary

Your demo package includes:

| File | Purpose |
|------|---------|
| `DEMO_VIDEO_SCRIPT.md` | Complete 2-minute narration script |
| `demo_visualizations.py` | Generate all performance charts |
| `VIDEO_PRODUCTION_GUIDE.md` | Detailed editing instructions |
| `quick_demo_run.bat` | Quick benchmark runner (Windows) |
| `QUICK_START_DEMO_VIDEO.md` | This file - fast guide |

---

## 🎯 Final Checklist

Before you submit your video:

- [ ] Video is 1:45-2:15 minutes long (within ±15 sec of 2:00)
- [ ] Shows all three algorithms (BFS, SSSP, CC)
- [ ] Performance numbers are visible and accurate
- [ ] Has opening title card with your name/university
- [ ] Has closing summary with final speedup
- [ ] Video resolution is 1080p or higher
- [ ] File format is MP4 (widely compatible)
- [ ] File size is under 200MB (for easy sharing)
- [ ] You've watched it fully at least twice
- [ ] Text is readable on different screens

---

## 🚀 You're Ready!

Follow these steps in order, and in 4 hours you'll have a professional demo video showing:

✅ Real performance improvements (3-4x speedup)
✅ Visual proof with charts and graphs
✅ Before/after comparisons
✅ Professional presentation quality
✅ Perfect for academic submission

**Good luck! Your GPU optimization work deserves to be showcased well! 🎉**

---

**Questions? Review:**
- DEMO_VIDEO_SCRIPT.md → What to say
- VIDEO_PRODUCTION_GUIDE.md → How to edit
- This file → Quick overview

**Now go create that video! 🎬**
