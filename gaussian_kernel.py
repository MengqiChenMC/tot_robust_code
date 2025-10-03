from jax import numpy as jnp
from jax import vmap

def sqeuclidean_distance(x, y):
    return jnp.sum((x-y)**2)

def rbf_kernel(x1, y1, x2, y2, lx, ly):
    KX = jnp.exp( -(1/(2*lx**2)) * sqeuclidean_distance(x1, x2))
    KY = jnp.exp( -(1/(2*ly**2)) * sqeuclidean_distance(y1, y2))
    return KX*KY

def k_jax(x1,y1,x2,y2,lx,ly):
    """Gaussian kernel compatible with JAX library"""

    mapx1 = vmap(lambda x1, y1, x2, y2: rbf_kernel(x1, y1, x2, y2, lx, ly), in_axes=(0, 0, None, None), out_axes=0)
    mapx2 = vmap(lambda x1, y1, x2, y2: mapx1(x1, y1, x2, y2), in_axes=(None, None, 0, 0), out_axes=1)
    K = mapx2(x1, y1, x2, y2)

    return K

def calculate_MMD(xsample,predicted_y,prepared_data,lx,ly,num_samples):
    kyy = k_jax(xsample, predicted_y, xsample, predicted_y, lx, ly)
    kxy = k_jax(xsample, predicted_y, prepared_data[:, 0], prepared_data[:, 1], lx, ly)
    # Zeroing the diagonal elements of kyy to exclude self-comparisons
    diag_indices = jnp.diag_indices_from(kyy)
    kyy = kyy.at[diag_indices].set(jnp.zeros(num_samples))
    # Calculate sums for MMD computation
    sum_kyy = jnp.sum(kyy)
    sum_kxy = jnp.sum(kxy)
    # Compute the MMD-based loss
    mmd = (1 / (num_samples * (num_samples - 1))) * sum_kyy - (2 / (num_samples * num_samples)) * sum_kxy
    return mmd
