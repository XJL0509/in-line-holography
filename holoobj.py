import os
from math import gamma

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.io import savemat
import torch
from propagate import propagate_torch
import torch.nn.functional as F
from Model_Unet44 import ImprovedMWCNN
from torch.utils.data import DataLoader, Dataset

torch.manual_seed(0)

def psf2otf(psf, shape):
    psf_pad = np.zeros(shape, dtype=np.float32)
    center_y, center_x = psf.shape[0] // 2, psf.shape[1] // 2
    psf_pad[:psf.shape[0], :psf.shape[1]] = psf
    psf_pad = np.roll(psf_pad, -center_y, axis=0)
    psf_pad = np.roll(psf_pad, -center_x, axis=1)
    otf = np.fft.fft2(psf_pad)
    return otf.astype(np.complex64)


def gradient_op_fourier(img_tensor, Dh_dft, Dv_dft):
    img_dft = torch.fft.fft2(img_tensor)
    grad_h_dft = img_dft * Dh_dft
    grad_v_dft = img_dft * Dv_dft
    grad_h = torch.fft.ifft2(grad_h_dft)
    grad_v = torch.fft.ifft2(grad_v_dft)

    return grad_h, grad_v


# parameters
dim = 864
img_W = dim
img_H = dim
batch_size = 1

dist, pxsize, wavlen =   0.0205, 4.8e-6, 532e-9
N = dim

# ADMM parameters
Steps = 20000
LR = 0.03
lambda_tv = 0.05
beta      = 0.02
beta_max  = 2.0
rho       = 1.5
dtype = torch.float32
complex_dtype = torch.complex64


def mkdir(path):

    if not os.path.exists(path):
        os.makedirs(path)
result_save_path = './resultsobj3/'
mkdir(result_save_path)

diffraction_name = '07093.bmp'
measure_temp = np.array(plt.imread(diffraction_name), dtype=np.float32)
measure_temp = measure_temp[130:130+dim,255:255+dim]
# measure_temp /= measure_temp.max()
measure_temp = measure_temp / np.max(measure_temp)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
measure_np = np.sqrt(measure_temp)
measure_np = torch.tensor(measure_np).to(device).to(dtype)

measure_np_cpu = measure_np.cpu().detach().numpy()

#plt.imshow(measure_np_cpu, cmap='gray')
#plt.colorbar()
#plt.title("Measure Image")
#plt.show()
#savemat(os.path.join(result_save_path, f'measure.mat'),
 #               {'measure': measure_np_cpu})



# ...
h, w = dim, dim
Dh_psf = np.array([[0, 0, 0], [1, -1, 0], [0, 0, 0]], dtype=np.float32)
Dv_psf = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 0]], dtype=np.float32)
Dh_DFT = torch.from_numpy(psf2otf(Dh_psf, [h, w])).to(device)
Dv_DFT = torch.from_numpy(psf2otf(Dv_psf, [h, w])).to(device)


net = ImprovedMWCNN().to(device).to(dtype)
measure_tensor = measure_np.unsqueeze(0).unsqueeze(1).to(device).to(dtype)
optimizer = torch.optim.Adam(net.parameters(), lr=LR)


v_h = torch.zeros_like(measure_tensor, dtype=complex_dtype)
v_v = torch.zeros_like(measure_tensor, dtype=complex_dtype)
mu_h = torch.zeros_like(measure_tensor, dtype=complex_dtype)
mu_v = torch.zeros_like(measure_tensor, dtype=complex_dtype)



def compare_psnr(img1, img2, max_val=255.0):
    if isinstance(img1, torch.Tensor):
        img1 = img1.detach().cpu().numpy()
    if isinstance(img2, torch.Tensor):
        img2 = img2.detach().cpu().numpy()
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 10 * np.log10((max_val ** 2) / mse)
    return psnr


def compute_spatial_tv_weight(out_complex, Dh_DFT, Dv_DFT):

    est_diff = propagate_torch(out_complex.squeeze(), dist, pxsize, wavlen, method='Angular Spectrum')
    out_measure = torch.abs(est_diff)
    fidelity_error_norm_sq = torch.sum((out_measure - measure_np) ** 2)

    grad_h, grad_v = gradient_op_fourier(out_complex, Dh_DFT, Dv_DFT)
    grad_norm = torch.sqrt(torch.abs(grad_h) ** 2 + torch.abs(grad_v) ** 2 + 1e-9)


    # (fidelity_error_norm_sq / (n * grad_norm))
    n_pixels = grad_norm.numel()

    weight = fidelity_error_norm_sq / (6 * h * w * grad_norm)
    return weight


print('start Complex TV ADMM optimization...')
for step in range(Steps):

    # --- Step 1: θ-subproblem ---
    optimizer.zero_grad()
    output = net(measure_tensor)
    output_amp = torch.sigmoid(output[:, 0:1, :, :])
    output_phase = output[:, 1:2, :, :]
    output_complex = torch.complex(output_amp * torch.cos(output_phase), output_amp * torch.sin(output_phase))
    est_diff = propagate_torch(output_complex.squeeze(), dist, pxsize, wavlen, method='Angular Spectrum')
    out_measure = torch.abs(est_diff)
    loss_fidelity = F.mse_loss(out_measure, measure_np)
    complex_grad_h, complex_grad_v = gradient_op_fourier(output_complex, Dh_DFT, Dv_DFT)
    loss_admm_h = torch.mean(torch.abs(complex_grad_h - (v_h - mu_h)) ** 2)
    loss_admm_v = torch.mean(torch.abs(complex_grad_v - (v_v - mu_v)) ** 2)
    loss_admm = beta / 2 * (loss_admm_h + loss_admm_v)
    total_loss = loss_fidelity + loss_admm

    total_loss.backward()
    optimizer.step()

    # --- Step 2: v-subproblem ---
    with torch.no_grad():
        output = net(measure_tensor).detach()
        output_amp = torch.sigmoid(output[:, 0:1, :, :])
        output_phase = output[:, 1:2, :, :]
        output_complex_detached = torch.complex(output_amp * torch.cos(output_phase),
                                                output_amp * torch.sin(output_phase))

        lambda_tv_spatial = compute_spatial_tv_weight(output_complex_detached, Dh_DFT, Dv_DFT)
        #lambda_tv_spatial=lambda_tv
        complex_grad_h, complex_grad_v = gradient_op_fourier(output_complex_detached, Dh_DFT, Dv_DFT)

        q_h = complex_grad_h + mu_h
        q_v = complex_grad_v + mu_v

        q_norm = torch.sqrt(torch.abs(q_h) ** 2 + torch.abs(q_v) ** 2 + 1e-9)

        threshold_spatial = lambda_tv_spatial / beta
        shrinkage_factor = torch.relu(1 - threshold_spatial / q_norm).to(complex_dtype)

        v_h = q_h * shrinkage_factor
        v_v = q_v * shrinkage_factor

    # --- Step 3: Dual variable
    with torch.no_grad():
        mu_h += (complex_grad_h - v_h)
        mu_v += (complex_grad_v - v_v)

    if step % 10 == 0:
        print(f'step:{step}  fidelity loss:{loss_fidelity.item():.6f}  admm_loss:{loss_admm.item():.6f}')

    if (step > 0 and step % 100 == 0):
        beta = min(beta * rho, beta_max)
        pha_out = output_phase.cpu().detach().numpy().squeeze()
        amp_out = output_amp.cpu().detach().numpy().squeeze()
        savemat(os.path.join(result_save_path, f'reconstruction_step_{step}.mat'),
                {'amp': amp_out, 'phase': pha_out})

        amp_out_normalized = (amp_out * 255).astype('uint8')
        pha_out_normalized = (pha_out - pha_out.min()) / (pha_out.max() - pha_out.min() + 1e-9) * 255
        pha_out_normalized = pha_out_normalized.astype('uint8')

        Image.fromarray(amp_out_normalized).convert('L').save(
            os.path.join(result_save_path, f'amp_step_{step}.bmp'))
      #  Image.fromarray(pha_out_normalized).convert('L').save(
       #     os.path.join(result_save_path, f'pha_step_{step}.bmp'))

        print('amplitude and phase results saved at step', step)