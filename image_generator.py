import os
import torch
import gc
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
from PIL import Image
import time
import subprocess

class ESRGANPipeline:
    """pipeline to generate an image with SDXL and upscale it with ESRGAN."""
    def __init__(self, device="cuda", base_size=512):
        self.device = device
        self.base_size = base_size
        os.makedirs('ESRGAN/LR', exist_ok=True) # checking the directories for ESRGAN input and output exist
        os.makedirs('ESRGAN/results', exist_ok=True)

    def clear_memory(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()

    def load_base_model(self):
        print("Loading SDXL model...")
        self.clear_memory()
        model = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            low_cpu_mem_usage=True
        )
        # optimizations for low-VRAM environments
        model.enable_attention_slicing(1)
        model.enable_model_cpu_offload()

        # Using a scheduler to define next step and noise level for each step
        scheduler = DPMSolverMultistepScheduler.from_config(
            model.scheduler.config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True
        )
        model.scheduler = scheduler
        return model

    def clear_folders(self):
        for folder in ['ESRGAN/LR', 'ESRGAN/results']:
            if not os.path.exists(folder): continue
            for file in os.listdir(folder):
                file_path = os.path.join(folder, file)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception as e:
                    print(f"Error clearing folders: {e}")

    def generate(self, prompt, negative_prompt="", target_size=2048):
        """The main generation and upscaling workflow."""
        start_time = time.time()
        self.clear_folders()

        # Enhancing prompts for better results
        base_prompt = f"{prompt}, professional photography, studio lighting, high-end DSLR, sharp focus, 8k quality"
        enhanced_negative = f"{negative_prompt}, blur, noise, grain, low quality, cartoon, painting, watermark, signature"

        # -- Generating Base Image with SDXL
        print(f"Generating {self.base_size}x{self.base_size} base image...")
        model = self.load_base_model()
        base_image = model(
            prompt=base_prompt,
            negative_prompt=enhanced_negative,
            width=self.base_size,
            height=self.base_size,
            num_inference_steps=40,
            guidance_scale=8.5,
        ).images[0]
        del model
        self.clear_memory()

        # -- Upscaling with ESRGAN 
        base_path = os.path.join('ESRGAN/LR', 'input.png')
        base_image.save(base_path)

        print("Running ESRGAN upscaling...")
        command = [
            "python", "ESRGAN/test.py", "ESRGAN/models/RRDB_ESRGAN_x4.pth"
        ]
        # Running the ESRGAN script as a separate process
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            print(f"ESRGAN failed to run. Error: {e.stderr}")
            return base_image, base_image # Returning base image if upscaling fails

        # -- resizing and returning final Image
        result_path = os.path.join('ESRGAN/results', 'input_rlt.png')
        if os.path.exists(result_path):
            final_image = Image.open(result_path)
            # Resizing if target size is different from 4x upscale
            if final_image.size[0] != target_size:
                final_image = final_image.resize(
                    (target_size, target_size),
                    Image.Resampling.LANCZOS
                )
        else:
            print("ESRGAN upscaling failed, returning base image.")
            final_image = base_image

        end_time = time.time()
        print(f"Total processing time: {end_time - start_time:.2f} seconds.")
        return final_image, base_image

def generate_image(prompt, negative_prompt="", target_size=2048):
    """A wrapper function to run the pipeline."""
    pipeline = ESRGANPipeline()
    return pipeline.generate(prompt.strip(), negative_prompt.strip(), target_size)