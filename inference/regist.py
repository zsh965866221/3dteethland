import numpy as np
import trimesh
import open3d as o3d
from scipy.linalg import svd

def trimesh_to_o3d_mesh(tm_mesh: trimesh.Trimesh) -> o3d.geometry.TriangleMesh:
    """将 Trimesh 转换为 Open3D 三角网格（修复只读数组+属性名错误）"""
    o3d_mesh = o3d.geometry.TriangleMesh()
    # 转换顶点（numpy -> o3d 向量，先copy确保可写）
    o3d_mesh.vertices = o3d.utility.Vector3dVector(tm_mesh.vertices.copy())
    # 转换面（Trimesh面是(n,3)，copy确保可写）
    o3d_mesh.triangles = o3d.utility.Vector3iVector(tm_mesh.faces.copy())
    
    # 转换顶点法向量（修复只读数组问题）
    if tm_mesh.vertex_normals is not None and len(tm_mesh.vertex_normals) > 0:
        vertex_normals = tm_mesh.vertex_normals.copy()
        o3d_mesh.vertex_normals = o3d.utility.Vector3dVector(vertex_normals)
    # 转换面法向量（核心修复：Open3D 中是 triangle_normals 而非 face_normals）
    if tm_mesh.face_normals is not None and len(tm_mesh.face_normals) > 0:
        face_normals = tm_mesh.face_normals.copy()
        o3d_mesh.triangle_normals = o3d.utility.Vector3dVector(face_normals)
    
    # 计算邻接信息（配准必需）
    o3d_mesh.compute_vertex_normals()
    o3d_mesh.compute_triangle_normals()
    return o3d_mesh

def o3d_mesh_to_trimesh(o3d_mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    """将 Open3D 三角网格转换为 Trimesh（修复属性名错误）"""
    # 提取顶点和面（o3d 向量 -> numpy 数组，copy避免只读）
    vertices = np.asarray(o3d_mesh.vertices).copy()
    faces = np.asarray(o3d_mesh.triangles).copy()
    
    # 提取顶点法向量（Open3D: vertex_normals）
    vertex_normals = None
    if o3d_mesh.has_vertex_normals():
        vertex_normals = np.asarray(o3d_mesh.vertex_normals).copy()
    # 提取面法向量（核心修复：Open3D 用 triangle_normals，转 Trimesh 时映射为 face_normals）
    face_normals = None
    if o3d_mesh.has_triangle_normals():  # 对应判断方法也改为 has_triangle_normals()
        face_normals = np.asarray(o3d_mesh.triangle_normals).copy()
    
    # 构建 Trimesh
    tm_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=vertex_normals,
        face_normals=face_normals,
        process=False  # 关闭自动处理，保留原始数据
    )
    return tm_mesh

def mesh_registration(
    source_tm: trimesh.Trimesh,
    target_tm: trimesh.Trimesh,
    voxel_size: float = 0.2  # 体素大小，根据网格尺度调整
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """
    对两个 Trimesh 网格进行 Open3D 配准
    :param source_tm: 源网格（待配准）
    :param target_tm: 目标网格（参考）
    :param voxel_size: 下采样体素大小，控制配准精度和速度
    :return: (配准后的源 Trimesh 网格, 4x4 变换矩阵)
    """
    # ---------------------- 1. 格式转换：Trimesh -> Open3D ----------------------
    source_o3d = trimesh_to_o3d_mesh(source_tm)
    target_o3d = trimesh_to_o3d_mesh(target_tm)

    # ---------------------- 2. 预处理：下采样 + 提取特征 ----------------------
    def preprocess_mesh(mesh, voxel_size):
        """网格预处理：下采样得到点云 + 提取FPFH特征"""
        # 网格转点云（均匀采样，或直接取顶点）
        pcd = mesh.sample_points_uniformly(number_of_points=50000)  # 均匀采样5000个点
        # 体素下采样
        pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
        # 计算法向量
        pcd_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
        )
        # 提取FPFH特征（配准核心特征）
        fpfh = o3d.pipelines.registration.compute_fpfh_feature(
            pcd_down,
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100)
        )
        return pcd_down, fpfh

    source_down, source_fpfh = preprocess_mesh(source_o3d, voxel_size)
    target_down, target_fpfh = preprocess_mesh(target_o3d, voxel_size)

    # ---------------------- 3. 粗配准：RANSAC ----------------------
    distance_threshold = voxel_size * 1.5  # 对应点距离阈值
    result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh,
        True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3,
        [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)
        ],
        o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
    )
    initial_transform = result_ransac.transformation  # 粗配准初始矩阵

    # ---------------------- 4. 精配准：ICP ----------------------
    # 点到面 ICP（精度更高，推荐）
    result_icp = o3d.pipelines.registration.registration_icp(
        source_down, target_down,
        max_correspondence_distance=voxel_size * 0.5,  # 精配准距离阈值更小
        init=initial_transform,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane()
    )
    final_transform = result_icp.transformation  # 最终配准矩阵
    print(f"配准完成，拟合误差：{result_icp.inlier_rmse:.4f}")

    # ---------------------- 5. 应用变换：Open3D网格 -> 配准后网格 ----------------------
    source_o3d_registered = source_o3d.transform(final_transform)

    # ---------------------- 6. 格式转换：Open3D -> Trimesh ----------------------
    source_tm_registered = o3d_mesh_to_trimesh(source_o3d_registered)

    return source_tm_registered, final_transform


def extract_scale_from_transform(transform_matrix):
    """
    从4x4变换矩阵中提取XYZ三个轴的缩放因子
    :param transform_matrix: 4x4齐次变换矩阵
    :return: scale_x, scale_y, scale_z (XYZ轴缩放因子)
    """
    # 提取3x3旋转/缩放矩阵
    rotation_scale_matrix = transform_matrix[:3, :3]
    
    # 方法1：SVD分解（最准确）
    U, S, Vt = svd(rotation_scale_matrix)
    # S中的三个值就是XYZ轴的缩放因子
    scale_x, scale_y, scale_z = S[0], S[1], S[2]
    
    # 方法2：简化版（仅适用于无剪切的均匀/非均匀缩放）
    # scale_x = np.linalg.norm(rotation_scale_matrix[:, 0])
    # scale_y = np.linalg.norm(rotation_scale_matrix[:, 1])
    # scale_z = np.linalg.norm(rotation_scale_matrix[:, 2])
    
    return scale_x, scale_y, scale_z
