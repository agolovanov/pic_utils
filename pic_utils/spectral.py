import numpy as np
from scipy import fft as _fft


def fftfreq(x: np.ndarray, k_size: int = None):
    from .units import split_magnitude_units, ensure_units

    if k_size is None:
        k_size = len(x)

    x, x_units = split_magnitude_units(x)
    dx = x[1] - x[0]

    k_units = x_units**-1 if x_units is not None else None
    k = ensure_units(2 * np.pi * _fft.fftshift(_fft.fftfreq(k_size, dx)), k_units)
    return k


def fft(
    f: np.ndarray,
    x: np.ndarray = None,
    *,
    padding_factor: float = 1.0,
    inverse: bool = False,
    normalize: bool = True,
    x0=None,
    axis: int = -1,
):
    """Perform 1D FFT over the data.

    Parameters
    ----------
    f : np.ndarray
        Data array. Axes other than ``axis`` are treated as batches.
    x : np.ndarray, optional
        One-dimensional coordinate axis with length ``f.shape[axis]``.
    padding_factor: float, default: 1
        increases the size of FFT transform by a factor by zero-padding the initial array

        For the inverse transform, reduces the size of the output array by this factor.
    inverse: bool, optional
        if True, performs inverse FFT, by default False
    normalize: bool, default: True
        if True and x is provided, applies a normalization such that
        sum |f|^2 dx = sum |f_fft|^2 dk.
    x0 : float, optional
        origin of the real-space axis for inverse transforms.
    axis : int, default: -1
        Array axis along which to transform. Other axes are treated as batches.

    Returns
    -------
    tuple | np.ndarray
        tuple of k, f_fft where k is the k-space axis and f_fft is the FFT of the input data

        If x is not provided, only FFT is returned.
    """
    from .units import split_magnitude_units, ensure_units

    if not -f.ndim <= axis < f.ndim:
        raise ValueError(f'Invalid {axis=} for data with dimensionality {f.ndim}')
    axis %= f.ndim
    axis_size = f.shape[axis]
    phase_shape = [1] * f.ndim
    phase_shape[axis] = -1

    if x is not None:
        if x.ndim != 1:
            raise ValueError(f'x should be a 1-D array, given dimensionality {x.ndim}')
        if len(x) != axis_size:
            raise ValueError(f'The length of x {len(x)} does not match the length of the data axis {axis_size}')

    if padding_factor < 1.0:
        raise ValueError('padding_factor should be greater than or equal to 1.0')

    if not inverse and x0 is not None:
        raise ValueError('x0 can only be provided for inverse transforms')

    f, f_units = split_magnitude_units(f)

    if inverse:
        # remove padding in the inverse transform instead
        k_size = round(axis_size / padding_factor)
        if x is not None and x0 is not None:
            phase = x * x0
            phase = phase.m_as('') if hasattr(phase, 'm_as') else phase
            f = f * np.exp(1j * phase).reshape(phase_shape)

        selection = [slice(None)] * f.ndim
        selection[axis] = slice(k_size)
        f_fft = ensure_units(_fft.ifft(_fft.ifftshift(f, axes=axis), axis=axis), f_units)[tuple(selection)]
    else:
        k_size = round(padding_factor * axis_size)
        f_fft = ensure_units(_fft.fftshift(_fft.fft(f, k_size, axis=axis), axes=axis), f_units)

    # Apply normalization whenever the coordinate axis is provided.
    if normalize and x is not None:
        dx = x[1] - x[0]

        if inverse:
            norm_factor = axis_size * dx / np.sqrt(2 * np.pi)
        else:
            norm_factor = dx / np.sqrt(2 * np.pi)

        f_fft = f_fft * norm_factor

    if x is not None:
        if inverse:
            k = fftfreq(x)[:k_size]
            k -= k[0]
            if x0 is not None:
                k += x0
        else:
            k = fftfreq(x, k_size)
            phase = k * x[0]
            phase = phase.m_as('') if hasattr(phase, 'm_as') else phase
            f_fft = f_fft * np.exp(-1j * phase).reshape(phase_shape)

        return k, f_fft
    else:
        return f_fft


def fft2(
    f: np.ndarray,
    x: np.ndarray = None,
    y: np.ndarray = None,
    *,
    padding_factor: float = 1.0,
    inverse: bool = False,
    normalize: bool = True,
    x0=None,
    y0=None,
):
    """Perform 2D FFT over the data.

    Parameters
    ----------
    f : np.ndarray
        data array
    x : np.ndarray, optional
        the x axis, should be of the same size a f.shape[1]
    y : np.ndarray, optional
        the y axis, should be of the same size a f.shape[0]
    padding_factor: float, optional
        increases the size of FFT transform by a factor by zero-padding the initial array, by default 1.0

        For the inverse transform, reduces the size of the output array by this factor.
    inverse: bool, optional
        if True, performs inverse FFT, by default False
    normalize: bool, default: True
        if True and x and y are provided, applies a normalization such that
        sum |f|^2 dx dy = sum |f_fft|^2 dkx dky.
    x0, y0 : float, optional
        origins of the real-space axes for inverse transforms.

    Returns
    -------
    tuple | np.ndarray
        tuple of kx, ky, f_fft where kx and ky are the k-space axes and f_fft is the 2D FFT of the input data.

        If x and y are not provided, only the 2D FFT is returned.
    """
    from .units import split_magnitude_units, ensure_units

    if f.ndim != 2:
        raise ValueError(f'f should be a 2D array, given dimensionality {f.ndim}')

    if x is not None:
        if x.ndim != 1:
            raise ValueError(f'x should be a 1-D array, given dimensionality {x.ndim}')
        if len(x) != f.shape[1]:
            raise ValueError(f'The length of x {len(x)} does not match the length of the axis {f.shape[1]}')
    if y is not None:
        if y.ndim != 1:
            raise ValueError(f'y should be a 1-D array, given dimensionality {y.ndim}')
        if len(y) != f.shape[0]:
            raise ValueError(f'The length of x {len(y)} does not match the length of the axis {f.shape[0]}')

    if padding_factor < 1.0:
        raise ValueError('padding_factor should be greater than or equal to 1.0')

    if not inverse and (x0 is not None or y0 is not None):
        raise ValueError('x0 and y0 can only be provided for inverse transforms')

    f, f_units = split_magnitude_units(f)

    if inverse:
        kx_size = int(round(f.shape[1] / padding_factor))
        ky_size = int(round(f.shape[0] / padding_factor))

        if x is not None and y is not None and (x0 is not None or y0 is not None):
            phase = 0
            if x0 is not None:
                phase = phase + x[None, :] * x0
            if y0 is not None:
                phase = phase + y[:, None] * y0
            phase = phase.m_as('') if hasattr(phase, 'm_as') else phase
            f = f * np.exp(1j * phase)

        f_fft = ensure_units(_fft.ifft2(_fft.ifftshift(f)), f_units)[:ky_size, :kx_size]
    else:
        kx_size = int(round(padding_factor * f.shape[1]))
        ky_size = int(round(padding_factor * f.shape[0]))

        f_fft = ensure_units(_fft.fftshift(_fft.fft2(f, (ky_size, kx_size))), f_units)

    # Apply normalization whenever both axes are provided.
    if normalize and x is not None and y is not None:
        dx = x[1] - x[0]
        dy = y[1] - y[0]

        if inverse:
            norm_factor = f.shape[0] * f.shape[1] * dx * dy / (2 * np.pi)
        else:
            norm_factor = (dx * dy) / (2 * np.pi)

        f_fft = f_fft * norm_factor

    if x is not None and y is not None:
        if inverse:
            kx = fftfreq(x)[:kx_size]
            ky = fftfreq(y)[:ky_size]
            kx -= kx[0]
            ky -= ky[0]
            if x0 is not None:
                kx += x0
            if y0 is not None:
                ky += y0
        else:
            kx = fftfreq(x, kx_size)
            ky = fftfreq(y, ky_size)
            phase = ky[:, None] * y[0] + kx[None, :] * x[0]
            phase = phase.m_as('') if hasattr(phase, 'm_as') else phase
            f_fft = f_fft * np.exp(-1j * phase)

        return kx, ky, f_fft
    else:
        return f_fft
