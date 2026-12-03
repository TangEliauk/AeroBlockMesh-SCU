"""
数据生成器 - 复现 DiPrete et al. 2023
生成轴对齐的矩形组合形状，类似论文中使用的CUBIT生成方式
"""

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
import random
from typing import List, Tuple


def generate_random_rectangles(
    n_rects: int,
    grid_size: int = 10,
    min_size: int = 2,
    max_size: int = 5,
    rng=random,
) -> List[Polygon]:
    """
    随机生成矩形列表
    
    Args:
        n_rects: 矩形数量
        grid_size: 网格大小
        min_size: 矩形最小边长
        max_size: 矩形最大边长
    
    Returns:
        rectangles: 矩形列表
    """
    rects = []
    for _ in range(n_rects):
        w = rng.randint(min_size, max_size)
        h = rng.randint(min_size, max_size)
        x = rng.randint(0, grid_size - w)
        y = rng.randint(0, grid_size - h)
        rects.append(box(x, y, x + w, y + h))
    return rects


def combine_rectangles(rects: List[Polygon]) -> Polygon:
    """
    合并重叠的矩形为单个多边形
    
    Args:
        rects: 矩形列表
    
    Returns:
        combined: 合并后的多边形
    """
    if not rects:
        return None
    
    combined = unary_union(rects)
    
    # 简化以提高数值稳定性
    combined = combined.simplify(0.01, preserve_topology=True)
    
    return combined


def clean_shape(polygon: Polygon) -> Polygon:
    """
    清理形状: 去除共线顶点、确保轴对齐、移除小边
    
    Args:
        polygon: 原始多边形
    
    Returns:
        cleaned: 清理后的多边形
    """
    if polygon.geom_type == 'MultiPolygon':
        polygon = max(polygon.geoms, key=lambda g: g.area)
    
    coords = list(polygon.exterior.coords)
    if len(coords) <= 4:  # 三角形不需要清理
        return polygon
    
    # 去除共线顶点
    cleaned_coords = [coords[0]]
    for i in range(1, len(coords) - 1):
        p0 = np.array(cleaned_coords[-1])
        p1 = np.array(coords[i])
        p2 = np.array(coords[i + 1])
        
        v1 = p1 - p0
        v2 = p2 - p1
        
        # 检查是否共线
        cross = abs(v1[0] * v2[1] - v1[1] * v2[0])
        if cross > 1e-8 or np.dot(v1, v2) < -1e-8:
            cleaned_coords.append(coords[i])
    
    # 确保闭合
    cleaned_coords.append(cleaned_coords[0])
    
    try:
        new_poly = Polygon(cleaned_coords)
        if new_poly.is_valid and new_poly.area > 1e-8:
            return new_poly
    except Exception:
        pass
    
    return polygon


def snap_to_grid(polygon: Polygon, grid_size: int = 10) -> Polygon:
    """
    将多边形顶点对齐到整数网格
    
    Args:
        polygon: 原始多边形
        grid_size: 网格大小
    
    Returns:
        snapped: 对齐后的多边形
    """
    if polygon.geom_type == 'MultiPolygon':
        sub_polys = [snap_to_grid(p, grid_size) for p in polygon.geoms]
        return unary_union(sub_polys)
    
    coords = list(polygon.exterior.coords)
    snapped_coords = []
    
    for c in coords:
        snapped_coords.append((
            round(c[0]),
            round(c[1])
        ))
    
    # 去除重复点
    unique_coords = [snapped_coords[0]]
    for i in range(1, len(snapped_coords)):
        if snapped_coords[i] != unique_coords[-1]:
            unique_coords.append(snapped_coords[i])
    
    # 确保闭合
    if unique_coords[0] != unique_coords[-1]:
        unique_coords.append(unique_coords[0])
    
    try:
        return Polygon(unique_coords)
    except Exception:
        return polygon


def generate_training_shapes(
    n_shapes: int = 37,
    min_rects: int = 2,
    max_rects: int = 10,
    grid_size: int = 10,
    seed: int = 42
) -> List[Polygon]:
    """
    生成训练形状集 (论文使用37个训练形状)
    
    Args:
        n_shapes: 形状数量
        min_rects: 最小矩形数量
        max_rects: 最大矩形数量
        grid_size: 网格大小
        seed: 随机种子
    
    Returns:
        shapes: 多边形列表
    """
    random.seed(seed)
    np.random.seed(seed)
    
    shapes = []
    attempts = 0
    max_attempts = n_shapes * 5
    
    while len(shapes) < n_shapes and attempts < max_attempts:
        attempts += 1
        
        # 随机确定矩形数量
        n_rects = random.randint(min_rects, max_rects)
        
        # 生成矩形
        rects = generate_random_rectangles(n_rects, grid_size)
        
        # 合并
        combined = combine_rectangles(rects)
        
        if combined is None:
            continue
        
        # 清理并对齐
        cleaned = clean_shape(combined)
        snapped = snap_to_grid(cleaned, grid_size)
        
        if snapped.geom_type == 'MultiPolygon':
            # 只保留最大的多边形
            snapped = max(snapped.geoms, key=lambda g: g.area)
        
        # 检查是否有效
        coords = np.array(snapped.exterior.coords[:-1])
        n_vertices = len(coords)
        
        if n_vertices < 4:  # 三角形
            continue
        
        if n_vertices > 20:  # 太复杂
            continue
        
        # 检查是否轴对齐
        is_axis_aligned = True
        for i in range(n_vertices):
            p1 = coords[i]
            p2 = coords[(i + 1) % n_vertices]
            dx = abs(p2[0] - p1[0])
            dy = abs(p2[1] - p1[1])
            if dx > 1e-6 and dy > 1e-6:
                is_axis_aligned = False
                break
        
        if not is_axis_aligned:
            continue
        
        # 检查不是矩形 (矩形不需要分解)
        if n_vertices == 4:
            # 跳过简单的矩形
            continue
        
        # 避免重复
        is_duplicate = False
        for existing in shapes:
            if abs(existing.area - snapped.area) < 1e-6:
                if abs(existing.length - snapped.length) < 1e-6:
                    is_duplicate = True
                    break
        
        if not is_duplicate:
            shapes.append(snapped)
    
    print(f"Generated {len(shapes)} training shapes")
    return shapes


def generate_test_shapes(
    n_shapes: int = 12,
    grid_size: int = 10,
    seed: int = 123
) -> List[Polygon]:
    """
    生成测试形状集 (论文使用12个独立测试形状)
    """
    return generate_training_shapes(
        n_shapes=n_shapes,
        min_rects=3,
        max_rects=10,
        grid_size=grid_size,
        seed=seed
    )


def generate_simple_shapes() -> List[Polygon]:
    """
    生成一些简单的测试形状用于快速验证
    """
    shapes = []
    
    # L形
    l_shape = unary_union([
        box(0, 0, 2, 5),
        box(2, 0, 5, 2)
    ])
    shapes.append(snap_to_grid(l_shape, 5))
    
    # T形
    t_shape = unary_union([
        box(0, 0, 5, 2),
        box(2, 2, 3, 5)
    ])
    shapes.append(snap_to_grid(t_shape, 5))
    
    # U形
    u_shape = Polygon([
        (0, 0), (5, 0), (5, 4), (3, 4),
        (3, 2), (2, 2), (2, 4), (0, 4)
    ])
    shapes.append(u_shape)
    
    # 十字形
    cross_shape = unary_union([
        box(0, 2, 5, 3),
        box(2, 0, 3, 5)
    ])
    shapes.append(snap_to_grid(cross_shape, 5))
    
    # 阶梯形
    stair_shape = Polygon([
        (0, 0), (3, 0), (3, 2), (2, 2),
        (2, 4), (1, 4), (1, 3), (0, 3)
    ])
    shapes.append(stair_shape)
    
    # Z形
    z_shape = Polygon([
        (0, 0), (3, 0), (3, 2), (2, 2),
        (2, 1), (1, 1), (1, 3), (0, 3)
    ])
    shapes.append(z_shape)
    
    return shapes


if __name__ == '__main__':
    # 测试生成
    shapes = generate_training_shapes(n_shapes=10, seed=42)
    for i, shape in enumerate(shapes):
        coords = np.array(shape.exterior.coords[:-1])
        print(f"Shape {i}: {len(coords)} vertices, area={shape.area:.1f}")
    
    print("\nSimple shapes:")
    simple = generate_simple_shapes()
    for i, shape in enumerate(simple):
        coords = np.array(shape.exterior.coords[:-1])
        print(f"Shape {i}: {len(coords)} vertices, area={shape.area:.1f}")
