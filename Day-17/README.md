# Day 17 · OCR Document Reader

Read English text from an image with EasyOCR and Streamlit. Compare the original with the detected text and save a UTF-8 file using **Download .txt**.

## Run locally

Use Python 3.12, the version tested on Linux CPU. Open a terminal in the directory containing Day-17.

```bash
cd Day-17
python -m venv .venv
```

Activate the environment using the command for your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The first extraction needs internet access to download the English recognition and CRAFT detection weights into the user's EasyOCR cache (about 94 MiB unpacked). Later runs reuse them. Press Ctrl+C in the terminal to stop.

1. Select one of 15 samples or upload a PNG, JPEG or WebP image up to 10 MB and 25 megapixels.
2. Select **Grayscale** for a first pass and click **Extract text**.
3. Check amounts, names and reading order. Switch modes and extract again to compare.
4. Select **Download .txt** to save the current result. A blank image produces a warning and clears the previous download.

## How OCR works

Optical character recognition (OCR) turns text in pixels into searchable, editable characters. A detector locates text regions. A recognizer reads each crop as a character sequence, then software orders the regions. This reader puts each detected region on a new line. It does not reconstruct tables or guarantee that every word is detected.

Common uses include indexing scanned books, entering receipts, digitizing forms and reading signs. Shadows reduce contrast, blur obscures letter shapes, and multiple columns complicate reading order. Preprocessing can improve separation between letters and paper, but it can also magnify noise or change how words are grouped.

## Comparing OCR libraries and multithreading

All three can use multiple CPU threads. Threads inside one prediction and running several documents concurrently are separate choices.

| Library | Good fit and advantages | Limitations | Thread support |
| --- | --- | --- | --- |
| [Tesseract](https://github.com/tesseract-ocr/tessdoc/blob/main/FAQ.md) | Clean scans and searchable PDFs. Mature command-line engine with many language packs. | Needs a separate executable. Skew and scene backgrounds often need correction. | OpenMP-enabled builds parallelize parts of recognition. Set OMP_THREAD_LIMIT to cap threads. Use separate API instances for concurrent jobs. |
| [EasyOCR](https://www.jaided.ai/easyocr/documentation/) | Python projects mixing signs, receipts and scans. Built-in detection and recognition with CPU or GPU support. | Model downloads, CPU latency and occasional reading-order errors. | PyTorch uses CPU threads. [torch.set_num_threads](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html) sets intra-operation parallelism. EasyOCR workers are data-loading processes, not a thread count. |
| [PaddleOCR](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html) | Multilingual production pipelines with optional document orientation and distortion correction. | More runtime dependencies and model choices to configure. | Supported CPU backends expose cpu_threads. Use independent predictors or supported parallel pipelines for concurrent inference. |

I chose EasyOCR because one Python reader handles both scene text and documents without installing an external OCR executable. This project uses English on CPU, three PyTorch threads and zero data-loading workers. Streamlit serializes inference with a lock so sessions share the cached model safely. This experiment measures recognition errors only.

## Experiment

Run `python practice.py` from Day-17 to regenerate [results.csv](results.csv) and 45 raw UTF-8 files under [extracted](extracted). This overwrites the previous benchmark. The [15 inputs](images) are original rendered examples with controlled font sizes, colors, blur and simulated lighting. The note uses Caveat, a handwriting-style font. Real handwriting and camera photos were not tested.

The images and [reference transcripts](references.json) are included. Optional regeneration uses `python make_samples.py /path/to/Caveat.ttf` with DejaVu Sans, Sans Mono and Serif installed and the [Caveat variable font](https://github.com/google/fonts/tree/main/ofl/caveat) supplied as the argument.

- **Original** passes color pixels to EasyOCR.
- **Grayscale** converts to one intensity channel.
- **Enhanced** starts with grayscale, doubles images up to 1,200 pixels on the long edge using bicubic interpolation, stretches the intensity range and applies an unsharp mask.

Every mode corrects EXIF orientation, composites transparent areas onto white and limits the long edge to 2,400 pixels. The score is character error rate in percent. It counts insertions, deletions and substitutions divided by reference length after case folding and collapsing whitespace. Punctuation and word order count. Lower is better. Overall results pool edits across 1,087 reference characters.

| Sample | Original | Grayscale | Enhanced |
| --- | ---: | ---: | ---: |
| Printed memo | 14.56 | 14.56 | 2.91 |
| Receipt | 1.25 | 1.25 | 2.50 |
| Signboard | 0.00 | 0.00 | 0.00 |
| Book page | 16.31 | 16.31 | 17.02 |
| Script note | 47.92 | 47.92 | 22.92 |
| Rail ticket | 6.15 | 4.62 | 0.00 |
| Fine print | 5.15 | 5.15 | 20.62 |
| **All 15 images** | **8.00** | **7.73** | **7.54** |

Enhancement recovered the coach letter C and the correct time on the ticket. It also improved the memo and label. Grayscale alone removed the menu errors. The sign was already clear. On the book page, words such as “lamp” and “ferry” appeared at the end of the original output. The script note still read “Maya” as “Mava” after enhancement. Fine print and the shadowed journal got worse with sharpening. The combined enhancement test cannot isolate the effect of each individual step.

## Publishing

[GitHub project](https://github.com/qasim-codes784/MLB-Internship/tree/main/Day-17) For [Streamlit Community Cloud](https://share.streamlit.io/), push Day-17 to a GitHub repository, select **Create app**, choose the repository and branch, set the entry point to `Day-17/app.py` and select Python 3.12. If Day-17 itself is the repository root, use `app.py`. Allow network access for the first model download and enough memory for CPU inference. Test with a sample before sharing the deployed URL. Avoid uploading confidential documents to a public app.
