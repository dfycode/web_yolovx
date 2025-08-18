import os
import cv2
import sys
import time
import numpy as np
from rknnlite.api import RKNNLite
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from label_zh import coco_zh


def parse_rknn_output(outputs, scale, offset_x, offset_y, img_original_shape):
    """修正坐标解码：添加sigmoid激活+调整计算顺序，解决坐标重复问题"""
    print("输出张量形状:", outputs[0].shape)  # 应为 [1, 84, 8400]
    predictions = np.squeeze(outputs[0])  # 去除batch维度，得到 (84, 8400)
    print("去除batch后形状:", predictions.shape)

    # 确保输出格式为 (84, 8400)（84=4坐标+80类别）
    if predictions.shape == (8400, 84):
        predictions = predictions.T

    # 1. 提取原始输出（关键：YOLOv8输出的坐标是未激活的原始值，需sigmoid归一化）
    xywh_raw = predictions[:4, :]  # 未激活的中心x、y + 宽、高
    class_scores = predictions[4:, :]  # 80个类别的得分

    # 对坐标进行sigmoid激活，归一化到 [0,1]（核心修正1）
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    xywh = sigmoid(xywh_raw)  # 此时xywh为[0,1]的归一化值

    # 计算置信度和类别ID
    conf_scores = class_scores.max(axis=0)
    class_ids = class_scores.argmax(axis=0)

    print("最大置信度:", np.max(conf_scores))
    print("置信度大于0.5的数量:", np.sum(conf_scores > 0.5))

    # 2. 过滤低置信度框（阈值0.25，可根据需求调整）
    mask = conf_scores > 0.25
    xywh = xywh[:, mask]
    conf_scores = conf_scores[mask]
    class_ids = class_ids[mask]
    if len(conf_scores) == 0:
        return []

    # 3. 坐标解码：归一化xywh → 640x640图像的xyxy（左上角+右下角）
    # 修正计算顺序：先乘图像尺寸，再计算x1/y1/x2/y2（核心修正2）
    img_w, img_h = 640, 640  # 输入模型的图像尺寸
    cx = xywh[0, :] * img_w  # 中心x坐标（像素值）
    cy = xywh[1, :] * img_h  # 中心y坐标（像素值）
    w = xywh[2, :] * img_w   # 宽度（像素值）
    h = xywh[3, :] * img_h   # 高度（像素值）

    # 转换为左上角(x1,y1)和右下角(x2,y2)
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    # 4. 坐标还原：从640x640 Letterbox → 原始图像尺寸
    # 消除补黑区域影响，得到原始图像上的真实坐标
    x1 = (x1 - offset_x) / scale
    y1 = (y1 - offset_y) / scale
    x2 = (x2 - offset_x) / scale
    y2 = (y2 - offset_y) / scale

    # 5. 坐标裁剪：确保不超出原始图像边界（避免负数或超出图像尺寸）
    orig_h, orig_w = img_original_shape[:2]
    x1 = np.clip(x1, 0, orig_w)
    y1 = np.clip(y1, 0, orig_h)
    x2 = np.clip(x2, 0, orig_w)
    y2 = np.clip(y2, 0, orig_h)

    # 6. 过滤无效框（避免x1>=x2或y1>=y2的异常框，核心修正3）
    valid_mask = (x2 > x1) & (y2 > y1)
    x1 = x1[valid_mask]
    y1 = y1[valid_mask]
    x2 = x2[valid_mask]
    y2 = y2[valid_mask]
    conf_scores = conf_scores[valid_mask]
    class_ids = class_ids[valid_mask]
    if len(conf_scores) == 0:
        return []

    # 7. 生成结构化标签（去重：同一目标可能被多次检测，保留置信度最高的）
    labels = []
    used_classes = set()  # 避免同一类别重复添加（可选，根据需求调整）
    for i in range(len(conf_scores)):
        label_name = coco_zh[int(class_ids[i])]
        # 可选：同一类别只保留置信度最高的1个（如“公交车”只保留1个最优结果）
        if label_name in used_classes:
            # 找到已添加的同类别标签，保留置信度更高的
            for existing in labels:
                if existing["label"] == label_name:
                    if conf_scores[i] > existing["confidence"]:
                        existing.update({
                            "confidence": float(conf_scores[i]),
                            "bbox": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
                            "description": f"检测到{label_name}"
                        })
                    break
            continue
        # 添加新标签
        used_classes.add(label_name)
        labels.append({
            "label": label_name,
            "category": "物体",
            "confidence": float(conf_scores[i]),
            "bbox": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
            "description": f"检测到{label_name}"
        })

    return labels


def preprocess_image(image_path, input_size=(640, 640)):
    """修正预处理：输出NHWC格式（匹配模型需求），保留Letterbox缩放"""
    # 读取原始图像（BGR格式）
    img_original = cv2.imread(image_path)
    if img_original is None:
        raise ValueError(f"Failed to read image: {image_path}")
    orig_h, orig_w = img_original.shape[:2]

    # 1. Letterbox等比例缩放（核心：避免图像拉伸）
    scale = min(input_size[0]/orig_w, input_size[1]/orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    img_resized = cv2.resize(img_original, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # 补黑居中（640x640画布）
    img_letterbox = np.zeros((input_size[0], input_size[1], 3), dtype=np.uint8)
    offset_x = (input_size[0] - new_w) // 2
    offset_y = (input_size[1] - new_h) // 2
    img_letterbox[offset_y:offset_y+new_h, offset_x:offset_x+new_w, :] = img_resized

    # 2. BGR → RGB（YOLOv8训练用RGB格式）
    img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)

    # 3. 归一化：[0,255] → [0,1]（无均值减法，匹配YOLOv8训练逻辑）
    img_norm = img_rgb / 255.0

    # 4. 格式转换：保持NHWC（通道最后，与模型需求一致），仅加batch维度
    # 输出形状：(1, 640, 640, 3) → 符合RKNN的NHWC输入要求
    img_input = np.expand_dims(img_norm, axis=0).astype(np.float32)


    return img_input, scale, offset_x, offset_y, img_original.shape

def simulate_image_recognition(image_path, output_dir):
    model_dir = os.path.dirname(os.path.abspath(__file__))
    rknn_model_path = os.path.join(model_dir, 'yolov8n_rk3576.rknn')
    total_start = time.time()

    # 1. 加载RKNN模型
    load_start = time.time()
    rknn = RKNNLite()
    ret = rknn.load_rknn(rknn_model_path)
    if ret != 0:
        raise ValueError("Failed to load RKNN model")
    
    # 初始化运行时（RK3576自动使用NPU）
    ret = rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
    if ret != 0:
        raise ValueError("Init RKNN runtime failed!")
    load_end = time.time()
    print(f"模型加载耗时: {(load_end - load_start)*1000:.2f} ms")

    # 2. 图像预处理（输出NHWC格式）
    preprocess_start = time.time()
    img_input, scale, offset_x, offset_y, orig_shape = preprocess_image(image_path)
    preprocess_end = time.time()
    print(f"图像预处理耗时: {(preprocess_end - preprocess_start)*1000:.2f} ms")
    print(f"输入数据形状: {img_input.shape}")  # 应输出 (1, 640, 640, 3)

    # 3. 模型推理（指定data_format为NHWC，与输入格式完全匹配）
    inference_start = time.time()
    outputs = rknn.inference(inputs=[img_input], data_format='nhwc')  # 关键：NHWC格式
    print("推理输出形状:", [o.shape for o in outputs])
    print("推理输出最大值:", [np.max(o) for o in outputs])
    print("推理输出最小值:", [np.min(o) for o in outputs])
    inference_end = time.time()
    print(f"推理耗时: {(inference_end - inference_start)*1000:.2f} ms")

    # 4. 后处理
    postprocess_start = time.time()
    labels = parse_rknn_output(outputs, scale, offset_x, offset_y, orig_shape)
    postprocess_end = time.time()
    print(f"后处理耗时: {(postprocess_end - postprocess_start)*1000:.2f} ms")

    # 绘制标注框到原始图像上
    img_original = cv2.imread(image_path)
    for label in labels:
        bbox = label["bbox"]
        x1, y1, x2, y2 = map(int, bbox)
        confidence = label["confidence"]
        label_name = label["label"]
        
        # 绘制边界框
        cv2.rectangle(img_original, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # 添加标签文本
        label_text = f"{label_name}: {confidence:.2f}"
        cv2.putText(img_original, label_text, (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # 保存带标注的图像
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    # 生成输出路径
    image_name = os.path.basename(image_path)
    output_path = os.path.join(output_dir, f"{os.path.splitext(image_name)[0]}{os.path.splitext(image_name)[1]}")
    cv2.imwrite(output_path, img_original)

    # 释放资源
    rknn.release()
    total_end = time.time()
    print(f"总耗时: {(total_end - total_start)*1000:.2f} ms")

    return labels
