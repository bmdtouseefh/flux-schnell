import torch
from diffusers import FluxPipeline
from huggingface_hub import login
import time
import os
from dotenv import load_dotenv

load_dotenv()

login(os.getenv('login_token'))

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16).to('cuda')


prompts = ["A lion on a planet with extremely large trees", "A futuristic city floating above an ocean of lava", "A samurai riding a cybernetic dragon in the clouds", "An ancient temple built into a massive glacier", "A bustling alien marketplace on an asteroid", "A giant whale swimming through a desert of golden sand", "A medieval castle flying with giant balloon sails", "A jungle made of bioluminescent crystal plants", "A steam-powered train crossing a bridge between two moons", "A colossal robot sleeping under a forest canopy"] 

pipe("warm up", guidance_scale=0., num_inference_steps=1)

with torch.inference_mode():
    for i,prompt in enumerate(prompts,1):
        start = time.time()
        out = pipe(
            prompt=prompt,
            guidance_scale=0.,
            height=768,
            width=1360,
            num_inference_steps=4,
            max_sequence_length=256,
        ).images[0]
        i+=1
        end = time.time()
        print(i, f"{end - start:.2f} sec")
        out.save(f"image_{i}.png")
