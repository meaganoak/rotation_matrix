import numpy as np

def rotation_matrix_from_vector_to_z(p1, p2):

#Form vector from the cartesian coordinates of the atoms in which you want to align the magnetic axis (usually z)
    v = np.array(p2) - np.array(p1)
    v_norm = np.linalg.norm(v)
    if v_norm == 0:
        raise ValueError("Points p1 and p2 are identical, cannot define a vector.")
    v = v / v_norm  # normalize

#Define target vector (z-axis; change if you want something different)
    z_axis = np.array([0.0, 0.0, 1.0])

#Cross product and dot product
    cross = np.cross(v, z_axis)
    dot = np.dot(v, z_axis)

    if np.allclose(cross, 0):  # already aligned
        if dot > 0:
            R = np.eye(3)  # already along +z
        else:
#Rotation around x-axis (or any perpendicular axis)
            R = np.array([[1, 0,  0],
                          [0, -1, 0],
                          [0, 0, -1]])
    else:
#Build cross-product matrix
        kx, ky, kz = cross / np.linalg.norm(cross)
        K = np.array([[0, -kz, ky],
                      [kz, 0, -kx],
                      [-ky, kx, 0]])

#Rodrigues rotation formula
        angle = np.arccos(np.clip(dot, -1.0, 1.0))
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    return R, R.T, v


def print_matrix(M):
    for row in M:
        print(" ".join(f"{val: .6f}" for val in row))

if __name__ == "__main__":
#Change p1 and p2 for the two atomic coordinates
    p1 = [ -2.7955460,0.9710050,-0.1429410]
    p2 = [2.7955460,-0.9710050,-0.1429410]

    R, R_T, v = rotation_matrix_from_vector_to_z(p1, p2)

    print("Original vector (normalized):", v, "\n")

    print("Rotation matrix (math convention, column vectors):")
    print_matrix(R)
    print("\nRotation matrix TRANSPOSE (for QUAX=3 SINGLE_ANISO input):")
    print_matrix(R_T)

    # Test: rotate vector
    v_rot = R @ v
    print("\nRotated vector (should be [0,0,1]):", v_rot)
