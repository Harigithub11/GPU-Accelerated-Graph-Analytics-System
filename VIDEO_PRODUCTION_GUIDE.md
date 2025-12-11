# GPU Graph Analytics - Complete Video Production Guide

## 📹 2-Minute Demo Video Production Workflow

This guide will help you create a professional, publication-quality demo video showcasing your GPU optimization work.

---

## 🎯 Pre-Production Checklist

### 1. Environment Setup

#### Software Installation (All Free):
- [ ] **OBS Studio** - Screen recording (https://obsproject.com/)
- [ ] **DaVinci Resolve** - Video editing (https://www.blackmagicdesign.com/products/davinciresolve)
- [ ] **Audacity** - Audio recording/editing (https://www.audacityteam.org/)
- [ ] **Python 3.x + Matplotlib** - Chart generation

#### Project Files Ready:
- [ ] All executables compiled successfully
- [ ] Graph datasets available (20k, 50k, 100k, 200k vertices)
- [ ] Benchmark results collected or ready to collect
- [ ] DEMO_VIDEO_SCRIPT.md reviewed

#### Terminal Setup:
- [ ] Use a dark terminal theme (better for video)
- [ ] Increase font size to 16-18pt (readable in video)
- [ ] Use color scheme with good contrast
- [ ] Clear terminal history before recording

---

## 📊 Step 1: Generate Performance Visualizations

### Run the Visualization Script:

```bash
# Navigate to project directory
cd C:\Hari\SRM\7th Sem\GPU\Project\graph-analytics\graph-analytics

# Install required packages (if not already installed)
pip install matplotlib numpy pandas seaborn

# Generate all charts
python demo_visualizations.py
```

**Output:** You'll get 20+ visualization files in `demo_assets/` folder:
- Bar charts for each algorithm
- Scalability line graphs
- Before/after comparisons
- Summary tables

**Customization Tips:**
- Edit `SAMPLE_DATA` in `demo_visualizations.py` with your actual benchmark results
- Adjust colors if needed for better visibility
- Modify font sizes for different video resolutions

---

## 🎬 Step 2: Record Terminal Sessions

### 2.1 Configure OBS Studio for Terminal Recording

**Scene Setup:**
1. Open OBS Studio
2. Create new scene: "Terminal Demo"
3. Add source: "Window Capture" or "Display Capture"
4. Select your terminal window
5. Crop to remove unnecessary borders

**OBS Settings:**
- **Output:**
  - Recording Format: MP4
  - Encoder: x264
  - Quality: High (CQP 18-20)
  - Resolution: 1920x1080
  - Frame Rate: 30fps

- **Video:**
  - Base Resolution: 1920x1080
  - Output Resolution: 1920x1080
  - Downscale Filter: Lanczos

**Pro Tips:**
- Add a colored background behind terminal (solid color or subtle gradient)
- Add drop shadow to terminal for depth
- Consider adding a subtle border

### 2.2 Recording Plan

#### Recording Session 1: BFS Demo (Scene 3)
```bash
# Compile and run BFS benchmark
./benchmark_bfs_100k

# Or use the demo display script
./demo_terminal_display.sh
```

**What to Capture:**
- Clear screen at start
- Show graph loading message
- Display algorithm name and graph size
- Show all timing results (CPU, Phase 1, Phase 2, Phase 3)
- Show "VERIFIED ✓" message
- Pause 2-3 seconds at end

**Recording Tips:**
- Do a practice run first
- Keep mouse cursor out of frame
- Start recording 5 seconds before action
- End recording 5 seconds after last text appears

#### Recording Session 2: SSSP Demo (Scene 4)
Same process as BFS, but for SSSP algorithm.

#### Recording Session 3: Connected Components Demo (Scene 5)
Same process as BFS, but for Connected Components algorithm.

#### Recording Session 4: Side-by-Side Comparison
Record CPU and GPU running simultaneously in split terminals (if possible).

---

## 🎨 Step 3: Video Editing in DaVinci Resolve

### 3.1 Project Setup

1. **Create New Project**
   - Name: "GPU_Graph_Analytics_Demo"
   - Frame Rate: 30fps
   - Resolution: 1920x1080

2. **Import Media**
   - All terminal recordings
   - All charts from `demo_assets/`
   - Background music (optional, royalty-free)

3. **Timeline Setup**
   - Create main timeline: 2 minutes long
   - Add guide markers at each scene transition

### 3.2 Scene-by-Scene Editing

#### Scene 1: Opening (0:00 - 0:15)

**Elements:**
1. Title card (create in Fusion tab):
   ```
   GPU-Accelerated Graph Analytics
   Systematic 3-Phase Optimization
   SRM University
   ```
2. Fade in/out transitions
3. Background: Solid dark blue or graph animation

**Text Animation:**
- Use "Text+" effect in Fusion
- Animate from left or center
- Duration: 3-4 seconds per text line

#### Scene 2: Optimization Journey (0:15 - 0:30)

**Elements:**
1. Display `optimization_journey.png`
2. Add zoom/pan animation for interest
3. Highlight each phase with circular mask or arrow

**Fusion Tips:**
- Add drop shadow to images
- Use "Transform" node for zoom
- Use "Background" node for solid colors

#### Scene 3: BFS Demo (0:30 - 0:50)

**Elements:**
1. **Main:** Terminal recording (BFS execution)
2. **Overlay:** `bfs_speedup_100k.png` (appears at 10-second mark)
3. **Split-screen option:** Before/After comparison

**Editing Steps:**
1. Place terminal video on Video Track 1
2. Trim to show only relevant output (remove loading delays)
3. Add `bfs_speedup_100k.png` on Video Track 2
4. Position chart in corner or as overlay
5. Add fade in/out for smooth appearance

**Text Overlays to Add:**
- "BFS - 100,000 Vertices" (top)
- Speedup callout: "3.18x FASTER ✓" (appears when result shown)

#### Scene 4: SSSP Demo (0:50 - 1:10)

**Elements:**
1. Terminal recording (SSSP execution)
2. Overlay: `sssp_speedup_100k.png`
3. Optional: Path visualization animation

**Same editing approach as Scene 3**

**Text Overlays:**
- "Single-Source Shortest Path" (top)
- Speedup callout: "3.91x FASTER ✓"

#### Scene 5: Connected Components Demo (1:10 - 1:30)

**Elements:**
1. Terminal recording (CC execution)
2. Overlay: `cc_speedup_100k.png`
3. Optional: Component coloring animation

**Text Overlays:**
- "Connected Components" (top)
- Speedup callout: "3.05x FASTER ✓"

#### Scene 6: Performance Summary (1:30 - 1:50)

**Elements:**
1. Full-screen display of `summary_table.png`
2. Overlay of `scalability_chart.png`
3. Highlight key statistics

**Animation:**
- Pan across summary table
- Zoom into "Overall Average" row
- Highlight best results with colored circles

**Text Overlays:**
- "Performance Summary - Phase 3"
- "3.38x Average Speedup"
- "100% Correctness Verified ✓"

#### Scene 7: Technical Highlights (1:50 - 2:00)

**Elements:**
1. Quick montage of code snippets (optional)
2. Architecture diagram
3. Final statistics display

**Closing Title Card:**
```
GPU Graph Analytics
SRM University - 7th Semester

✓ 3 Algorithms Optimized
✓ 3 Phases Completed
✓ 3.38x Average Speedup
✓ Publication-Ready Results

[Your Name]
[GitHub/Contact if applicable]
```

### 3.3 Professional Touches

#### Text Styling:
- **Font:** Montserrat, Roboto, or Open Sans (clean, modern)
- **Title Size:** 72pt
- **Subtitle Size:** 48pt
- **Body Text:** 36pt
- **Colors:**
  - Primary: White or light blue
  - Accent: Green (#27AE60) for speedups
  - Background: Dark blue (#2C3E50) or black

#### Transitions:
- **Between scenes:** Simple cross-dissolve (0.5 seconds)
- **Within scenes:** Cut or quick fade
- **Avoid:** Fancy transitions (look unprofessional)

#### Effects to Add:
1. **Drop Shadows:** On all text and overlays
2. **Glow:** On important numbers (speedups)
3. **Color Correction:** Slight saturation boost for terminal
4. **Vignette:** Subtle darkening at edges (optional)

#### Animation Best Practices:
- Keep animations smooth (use Smooth or Ease In/Out curves)
- Don't overdo it - subtle is better
- Match animation timing to voiceover beats

---

## 🎙️ Step 4: Audio Production

### 4.1 Record Voiceover

**Setup:**
1. Use Audacity or OBS Studio
2. Find a quiet room
3. Use external microphone if available (phone earbuds work too)
4. Do a test recording first

**Recording Tips:**
- Read from DEMO_VIDEO_SCRIPT.md
- Speak slightly faster than normal conversation
- Emphasize key numbers: "THREE POINT NINE X"
- Add energy and enthusiasm
- Record each scene separately for easier editing

**Voiceover Checklist:**
- [ ] Scene 1 voiceover (0:00-0:15)
- [ ] Scene 2 voiceover (0:15-0:30)
- [ ] Scene 3 voiceover (0:30-0:50)
- [ ] Scene 4 voiceover (0:50-1:10)
- [ ] Scene 5 voiceover (1:10-1:30)
- [ ] Scene 6 voiceover (1:30-1:50)
- [ ] Scene 7 voiceover (1:50-2:00)

### 4.2 Audio Editing in Audacity

**Process Each Recording:**
1. **Noise Reduction:**
   - Select silent portion
   - Effect → Noise Reduction → Get Noise Profile
   - Select all → Effect → Noise Reduction → OK

2. **Normalize:**
   - Effect → Normalize
   - Set to -3.0 dB

3. **Compression:**
   - Effect → Compressor
   - Threshold: -12 dB
   - Ratio: 3:1

4. **EQ (Optional):**
   - Effect → Equalization
   - Boost 100-200 Hz slightly (warmth)
   - Reduce 3-4 kHz if voice sounds harsh

5. **Export:**
   - File → Export → Export as MP3
   - Quality: 192 kbps or higher

### 4.3 Background Music (Optional)

**Where to Find Royalty-Free Music:**
- YouTube Audio Library
- Incompetech.com
- Bensound.com
- FreeMusicArchive.org

**Music Guidelines:**
- Choose subtle, instrumental tracks
- Avoid music with strong beats or melodies
- Keep volume low (20-30% of voiceover)
- Fade in at start, fade out at end

**In DaVinci Resolve:**
1. Import music track to Audio Track 1
2. Set volume to -15 to -20 dB
3. Add keyframes for ducking (lower volume when speaking)
4. Add fade in/out at beginning and end

---

## 🎨 Step 5: Color Grading (Optional but Recommended)

### Quick Color Grade in DaVinci Resolve:

1. **Color Tab:**
   - Select all clips in timeline
   - Apply "Tech Demo" LUT or create custom grade

2. **Basic Corrections:**
   - Lift (shadows): Slightly blue tint
   - Gamma (midtones): Neutral
   - Gain (highlights): Slightly warm

3. **Saturation:**
   - Increase by 10-15% for vibrancy
   - Don't overdo it (looks unprofessional)

4. **Vignette:**
   - Add subtle darkening at edges
   - Helps focus attention on center

---

## 📤 Step 6: Export Settings

### DaVinci Resolve Export Settings:

**Go to Deliver Tab:**

1. **Format:** MP4
2. **Codec:** H.264
3. **Resolution:** 1920x1080
4. **Frame Rate:** 30fps
5. **Quality:**
   - Encoding Profile: High
   - Bitrate: 20-25 Mbps (VBR)
   - Audio: AAC, 192 kbps

6. **Advanced:**
   - Key Frame Interval: 30
   - Encoding Profile: Main or High

7. **Filename:** `GPU_Graph_Analytics_Demo_Final.mp4`

**Export Settings for Different Platforms:**

| Platform | Resolution | Bitrate | Notes |
|----------|-----------|---------|-------|
| YouTube | 1080p | 20 Mbps | Recommended |
| Email/Submit | 1080p | 10 Mbps | Smaller file size |
| Presentation | 1080p | 25 Mbps | Maximum quality |

---

## ✅ Final Quality Checklist

### Video Quality:
- [ ] All text is readable (test on different screens)
- [ ] Colors are consistent throughout
- [ ] No sudden audio spikes or drops
- [ ] Transitions are smooth
- [ ] All charts/graphs are visible and clear
- [ ] Terminal text is large enough to read
- [ ] No typos in text overlays

### Content Quality:
- [ ] Video length is 2:00 minutes (±5 seconds)
- [ ] All three algorithms are demonstrated
- [ ] Performance numbers are accurate
- [ ] Speedups are calculated correctly
- [ ] "VERIFIED ✓" appears for each algorithm
- [ ] Summary statistics match data shown

### Technical Quality:
- [ ] Video resolution is 1920x1080
- [ ] Frame rate is consistent (30fps)
- [ ] Audio is clear and balanced
- [ ] No background noise
- [ ] Music (if used) doesn't overpower voice
- [ ] File size is reasonable (<100 MB)

### Professional Polish:
- [ ] Consistent branding throughout
- [ ] Professional font choices
- [ ] Appropriate color scheme
- [ ] Clean, uncluttered layouts
- [ ] Smooth animations
- [ ] Clear narrative flow

---

## 🚀 Advanced Tips for Maximum Impact

### 1. Split-Screen Comparisons
Create dramatic before/after by showing CPU and GPU side-by-side:
```
+----------------+----------------+
|   CPU Running  |  GPU Running  |
|   (slow timer) | (fast timer)  |
+----------------+----------------+
```

### 2. Animated Progress Bars
Add animated progress bars showing speedup:
- Red bar (CPU baseline) = 100%
- Green bar (GPU Phase 3) = 30% (if 3x speedup)

### 3. Particle Effects
Add subtle particle effects to background (like flowing data):
- Use stock footage of digital rain
- Overlay at 10-20% opacity
- Gives "high-tech" feel

### 4. Screen Recording with Picture-in-Picture
Record yourself explaining while showing results:
- Small webcam feed in corner
- More engaging for viewers
- Optional but impactful

### 5. Comparison with State-of-the-Art
If you have data, compare with published results:
- "Comparable to Gunrock framework"
- "Matches performance of commercial solutions"

---

## 📋 Quick Reference: Timeline Structure

```
0:00 - 0:15  │ Opening Title + Problem Statement
             │ Assets: Title card, graph animation
             │
0:15 - 0:30  │ Optimization Journey
             │ Assets: optimization_journey.png
             │
0:30 - 0:50  │ BFS Demo
             │ Assets: Terminal recording, bfs_speedup_100k.png
             │
0:50 - 1:10  │ SSSP Demo
             │ Assets: Terminal recording, sssp_speedup_100k.png
             │
1:10 - 1:30  │ Connected Components Demo
             │ Assets: Terminal recording, cc_speedup_100k.png
             │
1:30 - 1:50  │ Performance Summary
             │ Assets: summary_table.png, scalability_chart.png
             │
1:50 - 2:00  │ Technical Highlights + Closing
             │ Assets: Code snippets, final stats
```

---

## 🎓 Resources & References

### Video Editing Tutorials:
- DaVinci Resolve Basics: https://www.youtube.com/watch?v=63Ln33O4p4c
- OBS Studio Setup: https://www.youtube.com/watch?v=EuSUPpoi0Vs
- Text Animation in Fusion: https://www.youtube.com/watch?v=K8S6YnToY7Q

### Design Resources:
- Color Palettes: https://coolors.co/
- Free Fonts: https://fonts.google.com/
- Icons: https://fontawesome.com/
- Stock Footage: https://www.pexels.com/videos/

### Royalty-Free Music:
- YouTube Audio Library: https://www.youtube.com/audiolibrary/music
- Incompetech: https://incompetech.com/music/
- Bensound: https://www.bensound.com/

---

## 💡 Common Issues & Solutions

### Issue: Terminal text too small in video
**Solution:** Increase terminal font to 18-20pt before recording

### Issue: Recording has screen tearing
**Solution:** Enable VSync in OBS, reduce frame rate to 30fps

### Issue: Audio out of sync with video
**Solution:** Use constant frame rate in OBS, not variable

### Issue: Video file too large
**Solution:** Use H.264 with VBR, target 10-15 Mbps bitrate

### Issue: Colors look washed out
**Solution:** Increase saturation by 10-15% in color grading

### Issue: Voiceover sounds echoey
**Solution:** Record in smaller room, use noise reduction in Audacity

---

## 📝 Final Notes

**Time Investment:**
- Visualization generation: 30 minutes
- Terminal recording: 1-2 hours (with practice)
- Video editing: 3-4 hours (first time)
- Audio recording/editing: 1-2 hours
- **Total: 6-9 hours for first video**

**Future Videos:**
Once you have the template, you can create updated versions in 1-2 hours.

**Publication Quality:**
This workflow produces videos suitable for:
- Academic presentations
- Conference submissions
- YouTube tech channels
- Portfolio demonstrations
- Job applications

---

**Good luck with your demo video! 🚀**

**Questions? Review:**
- DEMO_VIDEO_SCRIPT.md for content
- demo_visualizations.py for charts
- This guide for production workflow
