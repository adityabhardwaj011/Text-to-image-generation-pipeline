# SDXL + ESRGAN Image Upscaling Pipeline

This project generates a high-quality base image using Stable Diffusion XL (SDXL) and then upscales it to a higher resolution using ESRGAN. It's designed to be run easily in a Google Colab environment.

## Project Structure

-   `requirements.txt`: A list of all necessary Python libraries.
-   `image_generator.py`: The core Python module containing the main image generation and upscaling logic.
-   `demo.ipynb`: The interactive Jupyter Notebook used to run the pipeline.

## How to Use

1.  **Clone the Repository:**
    Clone this repository to your local machine.

2.  **Open in Google Colab:**
    Upload the entire folder to your Google Drive, then open `Collab_script.ipynb` in Google Colab.

3.  **Run the Cells:**
    -   Run the **first cell** in `Collab_script.ipynb` to install all dependencies and download the necessary models.
    -   Run the **second cell** to display the user interface.
    -   Enter your prompts, choose a target size, and click the "Generate Image" button and explore.