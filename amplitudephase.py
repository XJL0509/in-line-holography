import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from skimage.restoration import unwrap_phase
from scipy.io import savemat
import torch
import math
import tifffile
from propagate import propagate_torch
import torch.nn.functional as F
from Model_Unet44 import ImprovedMWCNN
#from model_Unet import basic_model
from scipy.io import savemat
#torch.manual_seed(0)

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
dim = 512
img_W = dim
img_H = dim
batch_size = 1
torch.manual_seed(1)

dist, pxsize, wavlen = 5, 5e-3, 0.5e-3
N = dim
target_size=(dim,dim)
# ADMM parameters
Steps = 4000
LR = 0.01
lambda_tv = 0.01
beta      = 0.5
beta_max  = 2.0
rho       = 1.5
dtype = torch.float32
complex_dtype = torch.complex64


def mkdir(path):

    if not os.path.exists(path):

        os.makedirs(path)
result_save_path = './resultssim/'
mkdir(result_save_path)
os.makedirs(os.path.join(result_save_path, 'pre_amplitude'), exist_ok=True)
os.makedirs(os.path.join(result_save_path, 'phase_image'), exist_ok=True)



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
gt_img = np.array(plt.imread('GT.png'), dtype=np.float32)
gt_img = gt_img / gt_img.max()
amp = torch.from_numpy(gt_img[:dim, :dim]).to(device).to(torch.float32)
pha= 1-amp
U_in = amp * torch.exp(1j*np.pi*pha)
diffraction = propagate_torch(U_in, dist, pxsize, wavlen, method='Angular Spectrum')
measure_np = torch.abs(diffraction) ** 2


P_signal = measure_np.mean()
SNR_dB = 30.0
SNR_linear = 10 ** (SNR_dB / 10.0)

noise_var = P_signal / SNR_linear
noise_std = torch.sqrt(noise_var)

noise = noise_std * torch.randn_like(measure_np)
measure_np= measure_np + noise

measure_tensor = measure_np.unsqueeze(0).unsqueeze(0).to(device).to(dtype)

A_sensor = torch.sqrt(torch.clamp(measure_np, min=0))
E_sensor = A_sensor * torch.exp(1j*torch.zeros_like(A_sensor))
U_bp = propagate_torch(E_sensor, -dist, pxsize, wavlen, method='Angular Spectrum')
z = torch.abs(U_bp).unsqueeze(0).unsqueeze(0).to(device).to(dtype)
z = z / (z.max() + 1e-12); z.requires_grad_(False)

#measure_np_cpu = measure_np.cpu().detach().numpy()
#plt.imshow(measure_np_cpu, cmap='gray')
#plt.colorbar()
#plt.title("Measure Image")
#plt.show()


best_loss = float('inf')
best_step = -1
best_mat_path = os.path.join(result_save_path, 'best_result.mat')
best_png_amp  = os.path.join(result_save_path, 'best_amp.png')
best_png_pha  = os.path.join(result_save_path, 'best_phase.png')
best_pth_path = os.path.join(result_save_path, 'net_best.pth')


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

def compute_spatial_tv_weight(out_complex, Dh_DFT, Dv_DFT):


    est_diff = propagate_torch(out_complex.squeeze(), dist, pxsize, wavlen, method='Angular Spectrum')
    out_measure = torch.abs(est_diff)**2
    fidelity_error_norm_sq = torch.sum((out_measure - measure_np) ** 2)

    grad_h, grad_v = gradient_op_fourier(out_complex, Dh_DFT, Dv_DFT)
    grad_norm = torch.sqrt(torch.abs(grad_h) ** 2 + torch.abs(grad_v) ** 2 + 1e-9)


    # (fidelity_error_norm_sq / (n * grad_norm))
    n_pixels = grad_norm.numel()

    weight = fidelity_error_norm_sq / (2 * h * w * grad_norm)

    return weight

gt_complex = U_in.to(device)                    # shape [H,W], complex64
gt_amp  = torch.abs(gt_complex).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
gt_phase = torch.angle(gt_complex).unsqueeze(0).unsqueeze(0)

print('start Complex TV ADMM optimization...')
for step in range(Steps):

    # --- Step 1: θ-subproblem ---
    optimizer.zero_grad()
    output = net(measure_tensor)
    output_amp = torch.sigmoid(output[:, 0:1, :, :])
    output_phase = output[:, 1:2, :, :]
    output_complex = torch.complex(output_amp * torch.cos(output_phase), output_amp * torch.sin(output_phase))
    est_diff = propagate_torch(output_complex.squeeze(), dist, pxsize, wavlen, method='Angular Spectrum')
    out_measure = torch.abs(est_diff)**2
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

        if total_loss.item() < best_loss:
            best_loss, best_step = total_loss.item(), step

            amp_best = output_amp.cpu().numpy().squeeze()
            pha_best = output_phase.cpu().numpy().squeeze()

            # save .mat
            savemat(os.path.join(result_save_path, 'best_result.mat'),
                    dict(amp=amp_best,
                         phase=pha_best,
                         loss=best_loss,
                         step=best_step,
                         complex=amp_best * np.exp(1j * pha_best)))

            # save PNG
            amp_img = (amp_best * 255).astype('uint8')
            pha_img = ((pha_best - pha_best.min())
                       / (pha_best.max() - pha_best.min() + 1e-9) * 255).astype('uint8')
            Image.fromarray(amp_img).save(
                os.path.join(result_save_path, 'best_amp.png'))
            Image.fromarray(pha_img).save(
                os.path.join(result_save_path, 'best_phase.png'))

    if step % 10 == 0:
        print(f'step:{step}  fidelity loss:{loss_fidelity.item():.6f}  admm_loss:{loss_admm.item():.6f}')

    if (step > 0 and step % 100 == 0):
        #beta = min(beta * rho, beta_max)
        amp_out = output_amp.cpu().detach().numpy().squeeze()
        pha_out = output_phase.cpu().detach().numpy().squeeze()

        amp_out_normalized = (amp_out * 255).astype('uint8')
        #pha_out_normalized = (pha_out - pha_out.min()) / (pha_out.max() - pha_out.min() + 1e-9) * 255
        #pha_out_normalized = pha_out_normalized.astype('uint8')

        estimated_phase = pha_out - np.min(pha_out)
        estimated_phase = (estimated_phase * 255 / np.pi).astype(np.uint8)
        pha_out_normalized  = Image.fromarray(estimated_phase)


        plt.imsave(result_save_path + '/pre_amplitude/' + 'amp%d.png' % step, amp_out_normalized, cmap='gray')
        plt.imsave(result_save_path + '/phase_image/' + 'pha%d.png' % step, pha_out_normalized, cmap='gray')

        print('amplitude and phase results saved at step', step)



