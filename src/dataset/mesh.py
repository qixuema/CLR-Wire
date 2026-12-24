"""Sample aligned meshes in the DataLoader worker."""
from pathlib import Path

import numpy as np


def paired_mesh_path(wire_path, mesh_dir, relative_to=None):
    """Mirror the shard path for audited datasets, or use the flat legacy layout."""
    wire = Path(wire_path)
    relative = wire.relative_to(relative_to) if relative_to else Path(wire.name)
    if '..' in relative.parts or relative.suffix != '.npz':
        raise ValueError(f'Invalid wireframe path {wire_path}')
    return Path(mesh_dir) / relative


def sample_mesh(path, count):
    """Draw fresh area-uniform XYZ samples and oriented unit normals."""
    with np.load(path, allow_pickle=False) as mesh:
        vertices = mesh['vertices'].astype(np.float32, copy=False)
        faces = mesh['faces']
        normals = mesh['normals'].astype(np.float32, copy=False) if 'normals' in mesh.files else None

    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f'Invalid vertices or triangle indices in {path}')

    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    weights = np.linalg.norm(cross, axis=1).astype(np.float64)
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f'No usable triangle area in {path}')

    if normals is None:
        # Older meshes split vertices at CAD face boundaries. Accumulate by
        # index, never by XYZ, so coincident vertices retain their sharp edges.
        normals = np.zeros_like(vertices)
        np.add.at(normals, faces, cross[:, None, :])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        np.divide(normals, lengths, out=normals, where=lengths > 0)
    elif normals.shape != vertices.shape or not np.isfinite(normals).all():
        raise ValueError(f'Invalid vertex normals in {path}')

    # Use the NumPy stream seeded by PyTorch for this worker. No per-file
    # seed or cached draws. Zero-area faces have zero probability.
    selected = np.random.choice(len(faces), count, p=weights / total)
    bary = np.random.dirichlet(np.ones(3), count).astype(np.float32)
    xyz = np.einsum('ni,nij->nj', bary, triangles[selected])
    directions = np.einsum('ni,nij->nj', bary, normals[faces[selected]])
    face_normals = cross[selected] / weights[selected, None].astype(np.float32)
    dot = (directions * face_normals).sum(axis=1)
    directions[dot < 0] *= -1
    fallback = np.abs(dot) < 1e-8
    directions[fallback] = face_normals[fallback]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return np.concatenate((xyz, directions), axis=1)
