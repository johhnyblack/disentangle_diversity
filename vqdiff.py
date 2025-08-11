import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), './'))

import torch
import numpy as np
from PIL import Image
import cv2
from scipy import linalg
import csv
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from skimage.metrics import structural_similarity as ssim
import torchvision.models as models
from torchvision import transforms
import lpips

from inference_VQ_Diffusion import VQ_Diffusion

def extract_resnet_features(images):
    """使用预训练ResNet提取特征"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    resnet = models.resnet50(weights='IMAGENET1K_V1').to(device)
    resnet.eval()
    
    feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    features = []
    with torch.no_grad():
        for img in images:
            img_tensor = transform(img).unsqueeze(0).to(device)
            feature = feature_extractor(img_tensor).squeeze().cpu().numpy().flatten()
            features.append(feature)
    
    return np.array(features)

def calculate_lpips_diversity(images):
    """计算图像的LPIPS多样性"""
    lpips_fn = lpips.LPIPS(net='alex').cuda()
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    tensor_images = []
    for img in images:
        tensor_img = transform(img).unsqueeze(0).cuda()
        tensor_images.append(tensor_img)
    
    lpips_scores = []
    n = len(tensor_images)
    
    with torch.no_grad():
        for i in range(n):
            for j in range(i + 1, n):
                lpips_score = lpips_fn(tensor_images[i], tensor_images[j]).item()
                lpips_scores.append(lpips_score)
    
    return {
        'mean_lpips': np.mean(lpips_scores),
        'std_lpips': np.std(lpips_scores)
    }

def calculate_pixel_diversity(images):
    """计算像素级多样性"""
    image_arrays = []
    for img in images:
        img_array = np.array(img.resize((256, 256))).astype(np.float32) / 255.0
        image_arrays.append(img_array.flatten())
    
    image_matrix = np.array(image_arrays)
    similarity_matrix = cosine_similarity(image_matrix)
    
    n = len(images)
    triu_indices = np.triu_indices(n, k=1)
    similarities = similarity_matrix[triu_indices]
    distances = 1 - similarities
    
    return {
        'mean_cosine_distance': np.mean(distances),
        'std_cosine_distance': np.std(distances)
    }

def calculate_image_quality_metrics(images):
    """计算图像质量指标"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 加载预训练的Inception网络用于FID
    inception = models.inception_v3(weights='IMAGENET1K_V1', transform_input=False).to(device)
    inception.eval()
    inception.fc = torch.nn.Identity()
    
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    features = []
    sharpness_scores = []
    
    with torch.no_grad():
        for img in images:
            # 获取Inception特征用于FID
            img_tensor = transform(img).unsqueeze(0).to(device)
            feature = inception(img_tensor).squeeze().cpu().numpy()
            features.append(feature)
            
            # 计算图像清晰度 (Laplacian variance)
            gray_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
            laplacian_var = cv2.Laplacian(gray_img, cv2.CV_64F).var()
            sharpness_scores.append(laplacian_var)
    
    return {
        'inception_features': np.array(features),
        'mean_sharpness': np.mean(sharpness_scores),
        'std_sharpness': np.std(sharpness_scores)
    }

def calculate_fid_score(real_features, generated_features):
    """计算FID分数"""
    # 计算均值和协方差
    mu_real = np.mean(real_features, axis=0)
    mu_gen = np.mean(generated_features, axis=0)
    
    sigma_real = np.cov(real_features, rowvar=False)
    sigma_gen = np.cov(generated_features, rowvar=False)
    
    # 计算FID
    diff = mu_real - mu_gen
    covmean, _ = linalg.sqrtm(sigma_real.dot(sigma_gen), disp=False)
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = diff.dot(diff) + np.trace(sigma_real + sigma_gen - 2 * covmean)
    return fid

def get_vqvae_latents(model, image):
    """获取VQ-VAE的潜在表示"""
    # 预处理图像
    if isinstance(image, Image.Image):
        image_array = np.array(image).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    else:
        image_tensor = image
    
    # 转换到正确的设备和数据类型
    image_tensor = image_tensor.to(model.device)
    image_tensor = image_tensor * 2.0 - 1.0  # 规范化到[-1, 1]
    
    with torch.no_grad():
        # 使用内容编解码器编码
        tokens = model.content_codec.get_tokens(image_tensor * 127.5 + 127.5)  # 转回[0, 255]
        return tokens['token']

def get_vqvae_quantized_latents(model, image):
    """获取VQ-VAE的量化后连续latent表示"""
    if isinstance(image, Image.Image):
        image_array = np.array(image).astype(np.float32)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    else:
        image_tensor = image
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    image_tensor = image_tensor.to(device)
    
    # 确保图像在[0,255]范围
    if image_tensor.max() <= 1.0:
        image_tensor = image_tensor * 255.0
    
    with torch.no_grad():
        # 使用content_codec的get_tokens方法获取token indices
        tokens_output = model.model.content_codec.get_tokens(image_tensor)
        token_indices = tokens_output['token']  # [B, H*W]
        
        # 从token indices获取对应的embedding表示
        # token_indices是展平的，需要重塑为2D
        batch_size = token_indices.shape[0]
        h, w = model.model.content_codec.token_shape  # [16, 16]
        token_indices_2d = token_indices.view(batch_size, h, w)
        
        # 获取codebook embedding - 使用EMAVectorQuantizer的embed_weight属性
        embedding_weight = model.model.content_codec.enc.quantize.embed_weight  # codebook embeddings
        
        # 将token索引转换为连续的embedding表示
        quantized_latents = embedding_weight[token_indices_2d.flatten()].reshape(
            batch_size, h, w, embedding_weight.shape[-1]
        ).permute(0, 3, 1, 2)  # [B, C, H, W]
        
        return quantized_latents

def decode_quantized_latents(model, quantized_latents):
    """从量化后的latent解码图像"""
    with torch.no_grad():
        batch_size = quantized_latents.shape[0]
        h, w = model.model.content_codec.token_shape  # [16, 16]
        
        # 获取codebook embedding - 使用EMAVectorQuantizer的embed_weight属性
        embedding_weight = model.model.content_codec.enc.quantize.embed_weight
        
        # 将连续的quantized_latents转换回最近的token indices
        # quantized_latents: [B, C, H, W] -> [B*H*W, C]
        flat_latents = quantized_latents.permute(0, 2, 3, 1).reshape(-1, quantized_latents.shape[1])
        
        # 找到最接近的codebook entry
        distances = torch.cdist(flat_latents, embedding_weight)
        token_indices = torch.argmin(distances, dim=1)
        
        # 重塑为[B, H*W]格式用于decode
        token_indices = token_indices.reshape(batch_size, h * w)
        
        # 使用content_codec的decode方法
        decoded_image = model.model.content_codec.decode(token_indices)
        
        return decoded_image

def run_vq_latent_perturbation_experiment():
    """VQ-Diffusion的latent扰动实验 - 对量化后的latent添加高斯噪声"""
    result_dir = "/home/users/nus/ophv119/scratch/VQ-Diffusion/vqdiff_results"
    os.makedirs(result_dir, exist_ok=True)
    
    print("Loading VQ-Diffusion model...")
    model = VQ_Diffusion(
        config='configs/ithq.yaml', 
        path='OUTPUT/pretrained_model/ithq_learnable.pth'
    )
    
    prompt = "a long exposure photo of waterfall"
    print(f"Generating base image with prompt: {prompt}")
    
    # 先生成基础图像
    model.inference_generate_sample_with_condition(
        prompt, 
        truncation_rate=0.86, 
        save_root=result_dir + "/temp", 
        batch_size=1
    )
    
    # 加载基础图像
    base_image_path = os.path.join(result_dir, "temp", prompt, "000000.png")
    base_image = Image.open(base_image_path).convert('RGB')
    base_image.save(os.path.join(result_dir, "base_image.png"))
    
    # 获取基础图像的量化latent表示
    base_quantized_latents = get_vqvae_quantized_latents(model, base_image)
    
    # 解码原始量化latent获得参考图像
    base_reconstructed_tensor = decode_quantized_latents(model, base_quantized_latents)
    base_reconstructed_np = base_reconstructed_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    base_reconstructed_np = np.clip(base_reconstructed_np, 0, 255).astype(np.uint8)
    base_reconstructed = Image.fromarray(base_reconstructed_np)
    base_reconstructed.save(os.path.join(result_dir, "base_reconstructed.png"))
    
    # 噪声扰动实验 - 使用连续的高斯噪声
    noise_scales = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
    
    results = []
    
    lpips_fn = lpips.LPIPS(net='alex').cuda()
    transform_lpips = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    for noise_scale in noise_scales:
        print(f"Processing noise scale {noise_scale}")
        
        if noise_scale == 0:
            perturbed_latents = base_quantized_latents.clone()
            latent_distance = 0.0
        else:
            # 对量化后的连续latent添加高斯噪声
            perturbation_noise = torch.randn_like(base_quantized_latents.float()) * noise_scale
            perturbed_latents = base_quantized_latents.float() + perturbation_noise
            perturbed_latents = perturbed_latents.to(base_quantized_latents.dtype)
            
            # 计算latent距离
            latent_distance = torch.norm(perturbation_noise).item()
        
        # 解码生成图像
        variant_image_tensor = decode_quantized_latents(model, perturbed_latents)
        variant_image_np = variant_image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        variant_image_np = np.clip(variant_image_np, 0, 255).astype(np.uint8)
        variant_image = Image.fromarray(variant_image_np)
        
        # 计算各种距离（与原始重构图像比较）
        # LPIPS
        base_tensor_lpips = transform_lpips(base_reconstructed).unsqueeze(0).cuda()
        variant_tensor_lpips = transform_lpips(variant_image).unsqueeze(0).cuda()
        with torch.no_grad():
            lpips_distance = lpips_fn(base_tensor_lpips, variant_tensor_lpips).item()
        
        # SSIM
        base_gray = np.array(base_reconstructed.convert('L'))
        variant_gray = np.array(variant_image.convert('L'))
        ssim_score = ssim(base_gray, variant_gray, data_range=255)
        ssim_distance = 1 - ssim_score
        
        # 像素余弦距离
        base_pixels = np.array(base_reconstructed.resize((256, 256))).flatten().astype(np.float32) / 255.0
        variant_pixels = np.array(variant_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
        pixel_cosine_distance = 1 - cosine_similarity([base_pixels], [variant_pixels])[0][0]
        
        # ResNet特征距离
        base_features = extract_resnet_features([base_reconstructed])
        variant_features = extract_resnet_features([variant_image])
        feature_cosine_distance = 1 - cosine_similarity(base_features, variant_features)[0][0]
        
        # MSE距离
        base_array = np.array(base_reconstructed.resize((256, 256))).astype(np.float32) / 255.0
        variant_array = np.array(variant_image.resize((256, 256))).astype(np.float32) / 255.0
        mse_distance = np.mean((base_array - variant_array) ** 2)
        
        results.append({
            'noise_scale': noise_scale,
            'latent_distance': latent_distance,
            'lpips_distance': lpips_distance,
            'ssim_distance': ssim_distance,
            'pixel_cosine_distance': pixel_cosine_distance,
            'feature_cosine_distance': feature_cosine_distance,
            'mse_distance': mse_distance
        })
        
        # 保存示例图像
        if noise_scale in [0, 0.01, 0.05, 0.1, 0.5, 1.0]:
            variant_image.save(os.path.join(result_dir, f"quantized_noise_{noise_scale}_decoded.png"))
    
    # 保存CSV结果
    csv_file = os.path.join(result_dir, "vq_quantized_latent_noise_sensitivity_results.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Noise Scale', 
            'Quantized Latent L2 Distance',
            'LPIPS Distance',
            'SSIM Distance',
            'Pixel Cosine Distance',
            'Feature Cosine Distance',
            'MSE Distance'
        ])
        
        for result in results:
            writer.writerow([
                result['noise_scale'],
                result['latent_distance'],
                result['lpips_distance'],
                result['ssim_distance'],
                result['pixel_cosine_distance'],
                result['feature_cosine_distance'],
                result['mse_distance']
            ])
    
    print(f"VQ quantized latent noise sensitivity results saved to {csv_file}")

def run_vq_codebook_subset_experiment():
    """VQ-Diffusion的codebook子集实验"""
    result_dir = "/home/users/nus/ophv119/scratch/VQ-Diffusion/vqdiff_results"
    os.makedirs(result_dir, exist_ok=True)
    
    print("Loading VQ-Diffusion model...")
    model = VQ_Diffusion(
        config='configs/ithq.yaml', 
        path='OUTPUT/pretrained_model/ithq_learnable.pth'
    )
    
    prompt = "a long exposure photo of waterfall"
    subset_ratios = [1.0, 0.75, 0.5, 0.25, 0.125]
    num_samples_per_subset = 100
    
    # 生成参考图像用于FID计算
    print("Generating reference images for FID calculation...")
    reference_images = []
    for i in range(50):
        model.inference_generate_sample_with_condition(
            prompt, 
            truncation_rate=0.86, 
            save_root=result_dir + f"/ref_temp_{i}", 
            batch_size=1
        )
        ref_path = os.path.join(result_dir, f"ref_temp_{i}", prompt, "000000.png")
        ref_image = Image.open(ref_path).convert('RGB')
        reference_images.append(ref_image)
    
    reference_quality = calculate_image_quality_metrics(reference_images)
    reference_features = reference_quality['inception_features']
    
    results = {}
    
    # 获取codebook - 使用EMAVectorQuantizer的embed_weight属性
    content_codec = model.model.content_codec
    original_embedding = model.model.content_codec.enc.quantize.embed_weight.data.clone()
    total_codes = original_embedding.shape[0]
    
    for subset_ratio in subset_ratios:
        print(f"Testing subset ratio: {subset_ratio:.1%}")
        
        if subset_ratio < 1.0:
            # 创建子集 - 限制codebook
            subset_size = int(total_codes * subset_ratio)
            subset_indices = torch.randperm(total_codes, device=original_embedding.device)[:subset_size]
            
            # 创建受限的embedding
            restricted_embedding = original_embedding.clone()
            mask = torch.ones(total_codes, dtype=torch.bool, device=original_embedding.device)
            mask[subset_indices] = False
            # 将未选中的embedding设置为极大值，使其不太可能被选择
            restricted_embedding[mask] = restricted_embedding[mask] + 1000.0
            
            # 应用受限embedding - 根据EMAVectorQuantizer结构修改embedding
            if hasattr(content_codec.enc.quantize, 'embedding'):
                if isinstance(content_codec.enc.quantize.embedding, torch.nn.Embedding):
                    content_codec.enc.quantize.embedding.weight.data = restricted_embedding
                else:
                    content_codec.enc.quantize.embedding.data = restricted_embedding
        
        # 生成样本
        generated_images = []
        for i in range(num_samples_per_subset):
            model.inference_generate_sample_with_condition(
                prompt, 
                truncation_rate=0.86, 
                save_root=result_dir + f"/subset_{subset_ratio}_sample_{i}", 
                batch_size=1
            )
            sample_path = os.path.join(result_dir, f"subset_{subset_ratio}_sample_{i}", prompt, "000000.png")
            sample_image = Image.open(sample_path).convert('RGB')
            generated_images.append(sample_image)
        
        # 计算多样性指标
        lpips_stats = calculate_lpips_diversity(generated_images)
        pixel_stats = calculate_pixel_diversity(generated_images)
        
        # SSIM多样性
        ssim_scores = []
        for i in range(len(generated_images)):
            for j in range(i + 1, len(generated_images)):
                img1_gray = np.array(generated_images[i].convert('L'))
                img2_gray = np.array(generated_images[j].convert('L'))
                ssim_score = ssim(img1_gray, img2_gray, data_range=255)
                ssim_scores.append(ssim_score)
        ssim_distance = 1 - np.mean(ssim_scores)
        
        # 特征多样性
        resnet_features = extract_resnet_features(generated_images)
        pca = PCA(n_components=min(10, len(resnet_features)-1))
        pca_features = pca.fit_transform(resnet_features)
        feature_diversity = np.mean(pca.explained_variance_ratio_)
        
        # 计算质量指标
        quality_metrics = calculate_image_quality_metrics(generated_images)
        generated_features = quality_metrics['inception_features']
        
        # 计算FID分数
        fid_score = calculate_fid_score(reference_features, generated_features)
        
        results[subset_ratio] = {
            'lpips_diversity': lpips_stats['mean_lpips'],
            'pixel_cosine_distance': pixel_stats['mean_cosine_distance'],
            'ssim_distance': ssim_distance,
            'feature_space_diversity': feature_diversity,
            'fid_score': fid_score,
            'mean_sharpness': quality_metrics['mean_sharpness']
        }
        
        # 恢复原始embedding
        if hasattr(content_codec.enc.quantize, 'embedding'):
            if isinstance(content_codec.enc.quantize.embedding, torch.nn.Embedding):
                content_codec.enc.quantize.embedding.weight.data = original_embedding
            else:
                content_codec.enc.quantize.embedding.data = original_embedding
    
    # 保存CSV结果
    csv_file = os.path.join(result_dir, "vq_codebook_subset_results.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Subset Ratio', 'LPIPS Diversity', 'Pixel Cosine Distance', 'SSIM Distance', 
            'Feature Space Diversity', 'FID Score', 'Mean Sharpness'
        ])
        
        for subset_ratio, result in results.items():
            writer.writerow([
                f"{subset_ratio:.1%}",
                result['lpips_diversity'],
                result['pixel_cosine_distance'],
                result['ssim_distance'],
                result['feature_space_diversity'],
                result['fid_score'],
                result['mean_sharpness']
            ])
    
    print(f"Codebook subset results saved to {csv_file}")

def run_vq_clip_embedding_noise_experiment():
    """对VQ-Diffusion中CLIP文本编码器的输出进行直接噪声扰动"""
    result_dir = "/home/users/nus/ophv119/scratch/VQ-Diffusion/vqdiff_results"
    os.makedirs(result_dir, exist_ok=True)
    
    print("Loading VQ-Diffusion model...")
    model = VQ_Diffusion(
        config='configs/ithq.yaml', 
        path='OUTPUT/pretrained_model/ithq_learnable.pth'
    )
    
    device = 'cuda'
    prompt = "a long exposure photo of waterfall"
    
    # 获取CLIP编码器的原始输出
    with torch.no_grad():
        # 使用condition_codec的标准接口获取CLIP token
        condition_tokens = model.model.condition_codec.get_tokens([prompt])
        base_clip_tokens = condition_tokens['token'].to(device)  # 确保在GPU上
        base_clip_mask = condition_tokens['mask'].to(device)  # 确保在GPU上
        
        # 通过condition_codec的embedding层获取连续特征
        if hasattr(model.model, 'transformer') and hasattr(model.model.transformer, 'condition_emb'):
            # 使用transformer的condition_emb获取embedding
            base_clip_features = model.model.transformer.condition_emb(base_clip_tokens)
        else:
            print("Warning: Could not find embedding layer, using token indices directly")
            base_clip_features = base_clip_tokens.float()
    
    print(f"Base CLIP features shape: {base_clip_features.shape}")
    print(f"Base CLIP features device: {base_clip_features.device}")
    
    # 首先生成无噪声的基准图像
    print("Generating base image with no noise...")
    hook_handle = None
    
    def base_forward_hook(module, input, output):
        # 返回原始的CLIP特征（无噪声）
        return base_clip_features.to(output.dtype)
    
    try:
        with torch.no_grad():
            data_i = {'text': [prompt], 'image': None}
            
            if hasattr(model.model.transformer, 'condition_emb'):
                hook_handle = model.model.transformer.condition_emb.register_forward_hook(base_forward_hook)
            
            model.model.guidance_scale = 1.0
            model_out = model.model.generate_content(
                batch=data_i,
                filter_ratio=0,
                replicate=1,
                content_ratio=1,
                return_att_weight=False,
                sample_type="top0.86r",
            )
            
            content = model_out['content']
            content_np = content.permute(0, 2, 3, 1).to('cpu').numpy().astype(np.uint8)[0]
            base_image = Image.fromarray(content_np)
            base_image.save(os.path.join(result_dir, "clip_base_image.png"))
            
    finally:
        if hook_handle is not None:
            hook_handle.remove()
    
    # 初始化LPIPS计算器
    lpips_fn = lpips.LPIPS(net='alex').cuda()
    transform_lpips = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # 噪声强度
    noise_scales = [0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    
    results = []
    
    for noise_scale in noise_scales:
        print(f"Processing CLIP noise scale: {noise_scale}")
        
        if noise_scale == 0:
            # 对于零噪声，直接使用基准图像
            noisy_image = base_image
            clip_distance = 0.0
        else:
            # 添加噪声到CLIP特征
            clip_noise = torch.randn_like(base_clip_features) * noise_scale
            noisy_clip_features = base_clip_features + clip_noise
            noisy_clip_features = noisy_clip_features.to(device)
            
            # 计算CLIP特征空间的距离
            clip_distance = torch.norm(clip_noise).item()
            
            # 生成带噪声的图像
            hook_handle = None
            
            def noisy_forward_hook(module, input, output):
                batch_size = output.shape[0]
                seq_len = output.shape[1]
                feature_dim = noisy_clip_features.shape[-1]
                
                # 调整noisy_clip_features的形状以匹配输出
                if noisy_clip_features.shape[1] != seq_len:
                    if noisy_clip_features.shape[1] > seq_len:
                        features = noisy_clip_features[:, :seq_len, :]
                    else:
                        pad_length = seq_len - noisy_clip_features.shape[1]
                        padding = torch.zeros(noisy_clip_features.shape[0], pad_length, feature_dim, 
                                            device=noisy_clip_features.device, dtype=noisy_clip_features.dtype)
                        features = torch.cat([noisy_clip_features, padding], dim=1)
                else:
                    features = noisy_clip_features
                
                # 扩展到正确的batch size
                if batch_size > features.shape[0]:
                    features = features.repeat(batch_size, 1, 1)
                
                return features[:batch_size].to(output.dtype)
            
            try:
                with torch.no_grad():
                    data_i = {'text': [prompt], 'image': None}
                    
                    if hasattr(model.model.transformer, 'condition_emb'):
                        hook_handle = model.model.transformer.condition_emb.register_forward_hook(noisy_forward_hook)
                    
                    model.model.guidance_scale = 1.0
                    model_out = model.model.generate_content(
                        batch=data_i,
                        filter_ratio=0,
                        replicate=1,
                        content_ratio=1,
                        return_att_weight=False,
                        sample_type="top0.86r",
                    )
                    
                    content = model_out['content']
                    content_np = content.permute(0, 2, 3, 1).to('cpu').numpy().astype(np.uint8)[0]
                    noisy_image = Image.fromarray(content_np)
                    
            finally:
                if hook_handle is not None:
                    hook_handle.remove()
        
        # 计算各种距离（与基准图像比较）
        # LPIPS
        base_tensor_lpips = transform_lpips(base_image).unsqueeze(0).cuda()
        noisy_tensor_lpips = transform_lpips(noisy_image).unsqueeze(0).cuda()
        with torch.no_grad():
            lpips_distance = lpips_fn(base_tensor_lpips, noisy_tensor_lpips).item()
        
        # SSIM
        base_gray = np.array(base_image.convert('L'))
        noisy_gray = np.array(noisy_image.convert('L'))
        ssim_score = ssim(base_gray, noisy_gray, data_range=255)
        ssim_distance = 1 - ssim_score
        
        # 像素余弦距离
        base_pixels = np.array(base_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
        noisy_pixels = np.array(noisy_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
        pixel_cosine_distance = 1 - cosine_similarity([base_pixels], [noisy_pixels])[0][0]
        
        # ResNet特征距离
        base_features = extract_resnet_features([base_image])
        noisy_features = extract_resnet_features([noisy_image])
        feature_cosine_distance = 1 - cosine_similarity(base_features, noisy_features)[0][0]
        
        # MSE距离
        base_array = np.array(base_image.resize((256, 256))).astype(np.float32) / 255.0
        noisy_array = np.array(noisy_image.resize((256, 256))).astype(np.float32) / 255.0
        mse_distance = np.mean((base_array - noisy_array) ** 2)
        
        # 图像质量指标
        quality_metrics = calculate_image_quality_metrics([noisy_image])
        
        results.append({
            'noise_scale': noise_scale,
            'clip_distance': clip_distance,
            'lpips_distance': lpips_distance,
            'ssim_distance': ssim_distance,
            'pixel_cosine_distance': pixel_cosine_distance,
            'feature_cosine_distance': feature_cosine_distance,
            'mse_distance': mse_distance,
            'sharpness': quality_metrics['mean_sharpness']
        })
        
        # 保存图像
        noisy_image.save(os.path.join(result_dir, f"clip_noise_{noise_scale}_image.png"))
        
        # 清理GPU内存
        torch.cuda.empty_cache()
    
    # 保存CSV结果
    csv_file = os.path.join(result_dir, "vq_clip_embedding_noise_distance_results.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Noise Scale', 'CLIP L2 Distance', 'LPIPS Distance', 'SSIM Distance',
            'Pixel Cosine Distance', 'Feature Cosine Distance', 'MSE Distance', 'Sharpness'
        ])
        
        for result in results:
            writer.writerow([
                result['noise_scale'],
                result['clip_distance'],
                result['lpips_distance'],
                result['ssim_distance'],
                result['pixel_cosine_distance'],
                result['feature_cosine_distance'],
                result['mse_distance'],
                result['sharpness']
            ])
    
    print(f"VQ CLIP embedding noise distance results saved to {csv_file}")

def run_vq_latent_diffusion_perturbation_experiment():
    """VQ-Diffusion的完整扩散过程latent扰动实验 - 使用已有的inference接口"""
    result_dir = "/home/users/nus/ophv119/scratch/VQ-Diffusion/vqdiff_results"
    os.makedirs(result_dir, exist_ok=True)
    
    print("Loading VQ-Diffusion model...")
    model = VQ_Diffusion(
        config='configs/ithq.yaml', 
        path='OUTPUT/pretrained_model/ithq_learnable.pth'
    )
    
    prompt = "a long exposure photo of waterfall"
    print(f"Using prompt: {prompt}")
    
    # 生成基准图像（无扰动的完整diffusion过程）
    print("Generating base image using full diffusion process...")
    model.inference_generate_sample_with_condition(
        prompt, 
        truncation_rate=0.86, 
        save_root=result_dir + "/diffusion_base", 
        batch_size=1
    )
    base_image_path = os.path.join(result_dir, "diffusion_base", prompt, "000000.png")
    base_image = Image.open(base_image_path).convert('RGB')
    base_image.save(os.path.join(result_dir, "diffusion_full_base_image.png"))
    
    # 获取基准图像的VQ latent表示（用于添加噪声）
    base_quantized_latents = get_vqvae_quantized_latents(model, base_image)
    
    # 初始化度量计算
    lpips_fn = lpips.LPIPS(net='alex').cuda()
    transform_lpips = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # 噪声强度
    noise_scales = [0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    
    results = []
    
    for noise_scale in noise_scales:
        print(f"Processing noise scale: {noise_scale}")
        
        if noise_scale == 0:
            # 零噪声，直接使用基准图像
            final_image = base_image
            latent_distance = 0.0
        else:
            # 添加噪声到量化latent，然后使用修改后的content_codec进行完整diffusion
            noise = torch.randn_like(base_quantized_latents) * noise_scale
            noisy_latents = base_quantized_latents + noise
            latent_distance = torch.norm(noise).item()
            
            # 使用hook拦截content_codec的get_tokens方法，返回噪声版本的tokens
            original_get_tokens = model.model.content_codec.get_tokens
            
            def get_noisy_tokens(data, **kwargs):
                # 将噪声latent转换为token indices
                with torch.no_grad():
                    batch_size = noisy_latents.shape[0] 
                    h, w = model.model.content_codec.token_shape
                    
                    # 获取codebook embedding
                    embedding_weight = model.model.content_codec.enc.quantize.embed_weight
                    
                    # 找到最接近的token indices
                    flat_latents = noisy_latents.permute(0, 2, 3, 1).reshape(-1, noisy_latents.shape[1])
                    distances = torch.cdist(flat_latents, embedding_weight)
                    token_indices = torch.argmin(distances, dim=1)
                    
                    # 重塑为[B, H*W]格式
                    token_indices = token_indices.reshape(batch_size, h * w)
                    
                    # 返回与原始get_tokens相同格式的输出
                    return {'token': token_indices}
            
            # 临时替换get_tokens方法
            model.model.content_codec.get_tokens = get_noisy_tokens
            
            try:
                # 使用标准的inference接口，但内部会使用我们的噪声tokens作为起点
                model.inference_generate_sample_with_condition(
                    prompt, 
                    truncation_rate=0.86, 
                    save_root=result_dir + f"/diffusion_noise_{noise_scale}", 
                    batch_size=1
                )
                
                final_image_path = os.path.join(result_dir, f"diffusion_noise_{noise_scale}", prompt, "000000.png")
                final_image = Image.open(final_image_path).convert('RGB')
                
            finally:
                # 恢复原始的get_tokens方法
                model.model.content_codec.get_tokens = original_get_tokens
        
        # 计算与基准图像的各种距离
        # LPIPS距离
        base_tensor = transform_lpips(base_image).unsqueeze(0).cuda()
        final_tensor = transform_lpips(final_image).unsqueeze(0).cuda()
        with torch.no_grad():
            lpips_distance = lpips_fn(base_tensor, final_tensor).item()
        
        # SSIM距离
        base_gray = np.array(base_image.convert('L'))
        final_gray = np.array(final_image.convert('L'))
        ssim_score = ssim(base_gray, final_gray, data_range=255)
        ssim_distance = 1 - ssim_score
        
        # 像素余弦距离
        base_pixels = np.array(base_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
        final_pixels = np.array(final_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
        pixel_cosine_distance = 1 - cosine_similarity([base_pixels], [final_pixels])[0][0]
        
        # ResNet特征距离
        base_features = extract_resnet_features([base_image])
        final_features = extract_resnet_features([final_image])
        feature_cosine_distance = 1 - cosine_similarity(base_features, final_features)[0][0]
        
        # MSE距离
        base_array = np.array(base_image.resize((256, 256))).astype(np.float32) / 255.0
        final_array = np.array(final_image.resize((256, 256))).astype(np.float32) / 255.0
        mse_distance = np.mean((base_array - final_array) ** 2)
        
        results.append({
            'noise_scale': noise_scale,
            'latent_distance': latent_distance,
            'lpips_distance': lpips_distance,
            'ssim_distance': ssim_distance,
            'pixel_cosine_distance': pixel_cosine_distance,
            'feature_cosine_distance': feature_cosine_distance,
            'mse_distance': mse_distance
        })
        
        # 保存示例图像
        if noise_scale in [0, 0.01, 0.05, 0.1, 0.5, 1.0]:
            final_image.save(os.path.join(result_dir, f"diffusion_full_noise_{noise_scale}_final.png"))
    
    # 保存结果
    csv_file = os.path.join(result_dir, "vq_diffusion_full_latent_noise_sensitivity_results.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Noise Scale', 'Latent L2 Distance', 'LPIPS Distance', 'SSIM Distance',
            'Pixel Cosine Distance', 'Feature Cosine Distance', 'MSE Distance'
        ])
        
        for result in results:
            writer.writerow([
                result['noise_scale'],
                result['latent_distance'],
                result['lpips_distance'],
                result['ssim_distance'],
                result['pixel_cosine_distance'],
                result['feature_cosine_distance'],
                result['mse_distance']
            ])
    
    print(f"VQ-Diffusion full pipeline noise sensitivity results saved to {csv_file}")

if __name__ == "__main__":    
    # print("\nRunning VQ-Diffusion latent perturbation experiment (VQ-VAE only)...")
    # run_vq_latent_perturbation_experiment()
    
    print("\nRunning VQ-Diffusion full diffusion pipeline latent perturbation experiment...")
    run_vq_latent_diffusion_perturbation_experiment()
    
    print("\nAll VQ-Diffusion experiments completed!")