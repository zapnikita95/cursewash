"""Run the already-installed LaMa weights locally for one bounded image crop."""
import os,socket,sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
weights=Path.home()/'.cache'/'torch'/'hub'/'checkpoints'/'big-lama.pt'
if not weights.is_file():raise FileNotFoundError('Local inpainting weights are not installed')
os.environ['LAMA_MODEL']=str(weights)
def _deny_network(*args,**kwargs):raise RuntimeError('Network is disabled for local inpainting')
socket.socket.connect=_deny_network
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
from PIL import Image
from simple_lama_inpainting import SimpleLama
if len(sys.argv)!=4:raise ValueError('Expected source, mask and output')
source,mask,dest=map(Path,sys.argv[1:])
with Image.open(source) as im: image=im.convert('RGB')
with Image.open(mask) as im: bitmap=im.convert('L')
if image.size!=bitmap.size or max(image.size)>1200:raise ValueError('Unsupported crop')
result=SimpleLama(device=torch.device('cpu'))(image,bitmap)
result.crop((0,0,*image.size)).save(dest,format='PNG')
