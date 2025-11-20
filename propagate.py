import torch

def propagate_torch(w_i: torch.Tensor,
                    dist: float,
                    pxsize: float,
                    wavlen: float,
                    method: str = 'Angular Spectrum') -> torch.Tensor:

    # ensure complex dtype
    assert w_i.is_complex(), "w_i must be a complex tensor"

    nx, ny = w_i.shape
    device = w_i.device
    real_dtype = w_i.real.dtype

    kx = torch.linspace(-1, 1 - 2 / ny, ny, device=device, dtype=real_dtype) * (torch.pi / pxsize)
    ky = torch.linspace(-1, 1 - 2 / nx, nx, device=device, dtype=real_dtype) * (torch.pi/ pxsize)
    KX, KY = torch.meshgrid(kx, ky, indexing='xy')

    # Wave number
    k = 2 * torch.pi / wavlen
    mask = (KX ** 2 + KY ** 2) < k ** 2
    kz = torch.sqrt(torch.clamp(k ** 2 - KX ** 2 - KY ** 2, min=0.0))

    U1 = torch.fft.fftshift(torch.fft.fft2(w_i))

    if method.lower() == 'fresnel':
        H = torch.exp(1j * k * dist) * torch.exp(-1j * dist * (KX**2 + KY**2) / (2 * k))*mask
    elif method.lower() == 'angular spectrum':
        H = torch.exp(1j * dist * kz)* mask
    else:
        raise ValueError("method must be 'Fresnel' or 'Angular Spectrum'")

    w_o = torch.fft.ifft2(torch.fft.ifftshift(U1 * H))


    return w_o
