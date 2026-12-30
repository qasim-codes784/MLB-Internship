# Day 19 · Document & Object Segmentation

This Streamlit app compares three ways to separate foreground pixels from the background. Keep text, a whole page or a single object. Download the selection as a black-and-white mask or as a transparent PNG.

[MLB-Internship repository](https://github.com/qasim-codes784/MLB-Internship) · [Day-19 folder after publishing](https://github.com/qasim-codes784/MLB-Internship/tree/main/Day-19)

**Public demo** No active Day 19 URL has been verified yet. Follow the ngrok steps below to add your forwarding link.

![Real handwriting in the Streamlit app](real_preview.png)

![Comparing an invoice with its shadow removed from the background](preview.png)

## Windows setup

Extract the ZIP. In File Explorer open the folder containing both **app.py** and **requirements.txt**. Click the address bar, type `powershell` and press Enter. This avoids guessing how many folders Windows created. These commands use Miniconda or Anaconda and a dedicated port so earlier Streamlit apps can remain open.

### First run

```powershell
conda create -n day19 python=3.12 -y
conda activate day19
python -m pip install -r requirements.txt
if ($LASTEXITCODE -eq 0) { python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8519 }
```

### Run again

Open PowerShell in the same folder. If the project is at `C:\Day-19`, you can also run `Set-Location "C:\Day-19"` first.

```powershell
conda activate day19
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8519
```

Open [the local app](http://127.0.0.1:8519). Keep the terminal open. Stop the app with Ctrl+C. No GPU or model download is required.

## Try the app

Choose **Document scans** for real handwriting, **Fruits-360** for produce on plain backgrounds or **Other photos** for everyday scenes. Expand **Compare with the reference mask** on a labeled example to check the selected output.

1. Under **Controlled examples**, select **04 Invoice**. Compare the raw masks. Notice how the fixed cutoff includes the shadow as ink. Click **Adaptive** to isolate the letters.
2. Select **07 Travel Log** and keep **Page** to retain the sheet including its text. For **09 Ring**, use **Object** so the hole stays transparent.
3. For **12 Touching Discs**, select **Otsu**, open **Watershed**, and click **Run watershed**. Three colors show the three estimated regions.
4. Choose **Upload** for your own JPG, PNG or WebP. Input limits are 12 MB, 24 megapixels and a minimum of 8 pixels per side. The longest edge is reduced to at most 1,600 pixels. Downloads use the processed size.
5. Compare the masks. White pixels are retained. If the selection is reversed, change **Foreground tone**. For a shadow, experiment with the adaptive window and offset. Select a result and download the cutout or mask. The preview checkerboard represents transparency.

For labeled samples with the original target, **Suggested** picks the highest overlap with the reference mask. For uploads, real photos and changed targets, it starts with Adaptive for ink and Otsu for objects or pages. Inspect those previews yourself. There is no known correct mask for a new upload.

## Segmentation basics

Image segmentation assigns labels to individual pixels. Object detection usually locates an object with a bounding box. A box around a ring includes the background through its center, while a segmentation mask can exclude that hole.

**Semantic segmentation** assigns a class to each pixel, such as road, car or sky. **Instance segmentation** also separates individual objects in the same class, such as two neighboring cars. This project uses classical foreground extraction. Watershed demonstrates how touching shapes can be separated without training a semantic classifier.

Applications include outlining tissue in medical images, identifying drivable road surfaces, measuring crop coverage, scanning documents and making product cutouts.

## How the code works

[segmentation.py](segmentation.py) converts RGB pixels to grayscale, applies all three algorithms and standardizes masks to 255 for the foreground and 0 for the background.

| Method | Threshold rule | Best starting point | Typical failure |
| --- | --- | --- | --- |
| Binary | One manually chosen cutoff, initially 127 | Strong contrast and even lighting | A shadow crosses the same cutoff as the object |
| Adaptive Gaussian | Local weighted mean in a 35 × 35 window, offset by 8 intensity levels | Text under gradual lighting changes | A broad solid interior looks like its neighborhood and disappears |
| Otsu | One automatic cutoff chosen to maximize separation between two intensity classes | An object and background with separate brightness peaks | A shadow can split the histogram more strongly than the object |

Auto tone assumes dark ink and light paper. For an object it estimates background brightness from the border. This can fail when the object touches an edge. Ink keeps all marks. Page closes narrow gaps and fills the largest outer contour. Object closes small gaps with a 5 × 5 ellipse and keeps the largest connected component. A mask becomes the PNG alpha channel for background removal.

**Watershed** starts from peaks in the distance to the background, grows those seeds, marks the outside as background and floods the unknown area on a smoothed image. Boundaries occur where regions meet. Weak peaks may merge objects and extra peaks can split a single object. [See the three-disc example](outputs/12_touching_discs/watershed.png).

## Measured results

There are **38 inputs**, including 23 real images and 15 controlled examples. The two labeled groups are evaluated separately. The 13 photos without labels are available for visual comparison only.

### Real document scans

| Test set | Binary | Adaptive | Otsu |
| --- | ---: | ---: | ---: |
| 10 H-DIBCO 2016 scans, mean IoU | 65.74% | 54.74% | **77.00%** |

Otsu led on 8 of 10 real scans. Binary won on scans 05 and 10. On scan 08, the fixed cutoff missed much of the ink (10.92% IoU). Otsu raised the cutoff to 172 and reached 60.50%. Adaptive can also pick up faint stains and background texture. These are local measurements on the bundled JPEG copies, not official competition scores.

### Controlled scenes

 The first 15 are controlled, programmatically rendered scenes with exact reference masks. Six target ink, two target the page and seven target objects. They include shadows, gradients, uneven lighting, faint ink, a dark backdrop and touching objects. 

Intersection over union (IoU) is the foreground area shared by the output and reference divided by their combined foreground area. The table averages final mask IoU per image at the default settings. Each image has equal weight.

| Target | Images | Binary | Adaptive | Otsu |
| --- | ---: | ---: | ---: | ---: |
| Ink | 6 | 27.17% | **99.85%** | 41.88% |
| Whole page | 2 | 68.24% | **99.95%** | 67.25% |
| Object | 7 | 59.64% | 17.90% | **72.72%** |
| Controlled images | 15 | 47.80% | **61.62%** | 59.66% |

**Adaptive performed best on the controlled scenes** because local thresholds followed lighting changes on the documents. With the shadowed invoice it reached 99.90% IoU compared with 17.47% for Binary. Otsu separated the low-contrast tag almost perfectly, while Binary missed it completely. The bottle under a brightness gradient was difficult for all methods. Even the best score was only 27.72%. The results describe these controlled examples and do not predict accuracy on arbitrary photos.

## Reproduce the experiment

From the project folder with the environment activated, run

```powershell
python practice.py
python -m unittest
```

[practice.py](practice.py) regenerates [scores.csv](outputs/scores.csv) and the output files. Each sample has grayscale, three raw thresholds, three final masks and one transparent selection. The highest unrounded IoU wins, with ties resolved in Binary, Adaptive, Otsu order. The unlabeled photos have Otsu previews only for the selected cutout. [samples.csv](samples.csv) lists the target and lighting for every input.

The sample images are bundled. Optional regeneration with `python -m pip install scikit-image==0.26.0` followed by `python make_samples.py` regenerates the first 18 inputs and the 15 synthetic masks. It retains the downloaded files and their entries. The three original photographs come from [scikit-image data](https://scikit-image.org/docs/stable/api/skimage.data.html). Coffee is by Rachel Michetti (CC0), Camera by Lav Varshney (CC0) and Coins from the Brooklyn Museum (no known copyright restrictions). The first 15 samples are original illustrations.

## Real image sources

[Source manifest](real_sources.csv) lists each added image, its source URL, and the matching label path when available. All files needed for the demo are bundled.

- **19–28** are ten handwritten scans and matching reference masks from the ICFHR 2016 Handwritten Document Image Binarization Contest (H-DIBCO 2016), via the [DIBCO mirror](https://github.com/hassan-khld/Binarization-DIBCO). Scans were converted from BMP to JPEG at quality 98 without resizing. Reference masks were inverted to white ink on black and stored as PNG. Examples use the native scan dimensions. The upload size limit applies to user uploads. Check the original dataset terms before redistributing the scans.
- **29–38** are original test photos of an apple, avocado, banana, red cabbage, carrot, cherry, cucumber, ginger, kiwi and blackberry from [Fruits-360 Original Size](https://github.com/fruits-360/fruits-360-original-size), copyright Mihai Oltean, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The JPEGs were renamed without editing. The derived grayscale images, masks and cutouts for these ten photos are also provided under CC BY-SA 4.0. They are algorithm outputs, not reference labels.

## Share using ngrok

Confirm the local app loads first. In a **second PowerShell window**, run the following with an authenticated ngrok installation. Use a fresh credential if an earlier one was exposed. Keep credentials outside the repository.

```powershell
ngrok http http://127.0.0.1:8519
```

Open the HTTPS URL shown next to Forwarding. Check that the invoice example loads from a phone using mobile data. If ngrok reports ERR_NGROK_8012, check that the local app is still running and that both commands use port 8519. The public link depends on both processes remaining active. Anyone with the link can access the app. Use non-sensitive sample images.

To insert the current forwarding URL in this README, open a **third PowerShell window** inside the project folder and run

```powershell
python ngrok_link.py
```

The helper reads the local agent on port 4040 and looks for an HTTPS tunnel to port 8519. If the agent uses a different port, copy the verified forwarding link into the Public demo line manually.

## Publish Day-19 on GitHub

Run the following in PowerShell from the extracted Day-19 folder. It assumes your existing MLB-Internship checkout is in OneDrive. It stops if the destination already exists or the repository has uncommitted changes.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $src = (Get-Location).Path
    $repo = "$HOME\OneDrive\Documents\GitHub\MLB-Internship"
    if (!(Test-Path "$src\segmentation.py")) { throw "Open PowerShell in Day-19 first." }
    Set-Location $repo
    if (git status --porcelain) { throw "Review your existing changes first." }
    git switch main
    if ($LASTEXITCODE -ne 0) { throw "Could not switch to main." }
    git pull --ff-only origin main
    if ($LASTEXITCODE -ne 0) { throw "Pull failed." }
    if (Test-Path ".\Day-19") { throw "Day-19 already exists. Review it before copying." }
    Copy-Item -LiteralPath $src -Destination ".\Day-19" -Recurse
    git add -- Day-19
    git status --short
}
```

Review the staged paths, then commit only this folder.

```powershell
git commit -m "Add Day 19 document and object segmentation with Streamlit" -- Day-19
if ($LASTEXITCODE -eq 0) { git push origin main }
```
