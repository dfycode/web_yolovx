import os
import cv2
import sys
import time
import numpy as np
import onnxruntime as ort  # 用于加载和推理 ONNX 模型
from label_zh import coco_zh  # 确保该文件存在，包含 COCO 类别中文映射

def parse_onnx_output(outputs):
    """解析 ONNX 模型输出，逻辑与 RKNN 后处理保持一致"""
    print("输出张量形状:", outputs[0].shape)  # YOLOv8 输出通常为 (1, 84, 8400)
    predictions = np.squeeze(outputs[0])  # 去除 batch 维度 -> (84, 8400)
    print("去除batch后形状:", predictions.shape)

    # 若形状为 (8400, 84)，转置为 (84, 8400)（适配不同导出参数）
    if predictions.shape == (8400, 84):
        predictions = predictions.T

    # 提取框坐标、置信度和类别 ID
    boxes = predictions[:4, :]  # 前4行：x_center, y_center, width, height（相对坐标）
    scores = predictions[4:, :].max(axis=0)  # 类别置信度（取最大值）
    print("最大置信度:", np.max(scores))
    print("置信度大于0.5的数量:", np.sum(scores > 0.5))

    class_ids = predictions[4:, :].argmax(axis=0)  # 最高置信度对应的类别 ID

    # 过滤低置信度结果（阈值 0.1）
    mask = scores > 0.5
    boxes = boxes[:, mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # 转换为结构化标签（与 RKNN 输出格式一致）
    labels = []
    for i in range(len(scores)):
        labels.append({
            "label": coco_zh[int(class_ids[i])],
            "category": "物体",
            "confidence": float(scores[i]),
            "description": f"检测到{coco_zh[int(class_ids[i])]}"
        })

    return labels

def simulate_onnx_recognition(image_path, onnx_model_path):
    total_start = time.time()

    # 1. 加载 ONNX 模型耗时
    load_start = time.time()
    # 初始化 ONNX Runtime 会话（使用 CPU 推理，可指定 providers 为 GPU 加速）
    session = ort.InferenceSession(
        onnx_model_path,
        providers=['CPUExecutionProvider']  # 若有 GPU 可添加 ['CUDAExecutionProvider']
    )
    # 获取输入节点名称（YOLOv8 通常为 'images'）
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape  # 通常为 (1, 3, 640, 640)
    print(f"ONNX 模型输入形状: {input_shape}")
    load_end = time.time()
    print(f"模型加载耗时: {(load_end - load_start)*1000:.2f} ms")

    # 2. 图像预处理耗时（与 RKNN 预处理保持一致）
    preprocess_start = time.time()
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"未找到图像文件: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB
    img = cv2.resize(img, (640, 640))  # 缩放至模型输入尺寸
    img = img / 255.0  # 归一化到 0-1 范围
    # ONNX 模型通常期望 NCHW 格式（与 RKNN 的 NHWC 不同，需注意）
    img = img.transpose(2, 0, 1)  # 转换为 (3, 640, 640)（CHW）
    img = np.expand_dims(img, axis=0).astype(np.float32)  # 最终形状 (1, 3, 640, 640)
    preprocess_end = time.time()

    # 保存预处理后的图像用于验证
    preprocessed_img = (img[0].transpose(1, 2, 0) * 255).astype(np.uint8)  # 转回 HWC
    preprocessed_img = cv2.cvtColor(preprocessed_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite("onnx_preprocessed_img.jpg", preprocessed_img)

    print(f"图像预处理耗时: {(preprocess_end - preprocess_start)*1000:.2f} ms")

    # 3. 推理耗时
    inference_start = time.time()
    # 输入数据需与模型期望格式一致（NCHW）
    outputs = session.run(None, {input_name: img})
    inference_end = time.time()
    print(f"推理输出形状:", [o.shape for o in outputs])
    print(f"推理输出最大值:", [np.max(o) for o in outputs])
    print(f"推理输出最小值:", [np.min(o) for o in outputs])
    print(f"推理耗时: {(inference_end - inference_start)*1000:.2f} ms")

    # 4. 后处理耗时
    postprocess_start = time.time()
    labels = parse_onnx_output(outputs)
    postprocess_end = time.time()
    print(f"后处理耗时: {(postprocess_end - postprocess_start)*1000:.2f} ms")

    total_end = time.time()
    print(f"总耗时: {(total_end - total_start)*1000:.2f} ms")

    return labels

if __name__ == '__main__':
    # 测试图像路径和 ONNX 模型路径（根据实际情况修改）
    image_path = './bus.jpg'
    onnx_model_path = 'yolov8n.onnx'  # 替换为你的 YOLOv8n ONNX 模型路径

    # 执行 ONNX 模型推理
    label = simulate_onnx_recognition(image_path, onnx_model_path)
    print("my_label:")
    print(label)

