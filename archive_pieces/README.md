
# Object Detection and Counting

## Project Description

This project focuses on detecting and counting coins using classical computer vision techniques with Python and OpenCV.

The objective is to process an image containing multiple coins, separate the objects from the background, detect their contours and calculate the total number of coins.

## Technologies

- Python
- OpenCV
- NumPy
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
Object_Detection_Counting/
│
├── dataset/
│   └── coins.png
│
├── notebooks/
│   └── Object_Detection.ipynb
│
├── results/
│   ├── coins_binary_global.png
│   ├── coins_binary_otsu.png
│   └── coins_binary_otsu_preview.png
│
├── src/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Part 1: Image Processing

**Responsible:** Wissal

This part focuses on image preprocessing and thresholding.

### Tasks

1. Load and display the original dataset.
2. Convert the image into grayscale.
3. Apply Gaussian Blur to reduce noise.
4. Apply Global Thresholding.
5. Apply Otsu Thresholding.
6. Compare both thresholding methods.
7. Generate and save the final binary image.

### Results

Two thresholding methods are tested:

- Global Thresholding (T = 120)
- Otsu Thresholding (T = 104)

Otsu Thresholding is selected as the initial binary image for the next processing stage.

### Generated Files

- `coins_binary_global.png`
- `coins_binary_otsu.png`
- `coins_binary_otsu_preview.png`

## Installation

Clone the repository:

```bash
git clone https://github.com/wissalhlm/Vision_Artificielle_Project.git
cd Object_Detection_Counting
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

`notebooks/Object_Detection.ipynb`

Run all cells to reproduce the preprocessing and thresholding results.

## Next Processing Stages

- Morphological Operations
- Contour Detection
- Object Counting
- Final Results and Visualization

