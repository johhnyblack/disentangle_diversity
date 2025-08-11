import torch
import torch.nn.functional as F
from diffusers import AmusedPipeline
import numpy as np
import lpips
from torchvision import transforms
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from skimage.metrics import structural_similarity as ssim
import torchvision.models as models
import pandas as pd
import csv
import cv2
from scipy import linalg
from sklearn.cluster import KMeans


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

def calculate_comprehensive_diversity(images):
    """计算综合多样性指标"""
    if len(images) < 2:
        return {
            'lpips': {'mean_lpips': 0.0, 'std_lpips': 0.0},
            'pixel': {'mean_cosine_distance': 0.0, 'std_cosine_distance': 0.0},
            'ssim': {'mean_ssim_distance': 0.0, 'std_ssim': 0.0},
            'feature_diversity': 0.0
        }
    
    print("  Calculating LPIPS diversity...")
    lpips_stats = calculate_lpips_diversity(images)
    
    print("  Calculating pixel diversity...")
    pixel_stats = calculate_pixel_diversity(images)
    
    print("  Calculating SSIM diversity...")
    ssim_scores = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            img1_gray = np.array(images[i].convert('L'))
            img2_gray = np.array(images[j].convert('L'))
            ssim_score = ssim(img1_gray, img2_gray, data_range=255)
            ssim_scores.append(ssim_score)
    
    ssim_stats = {
        'mean_ssim': np.mean(ssim_scores),
        'std_ssim': np.std(ssim_scores),
        'mean_ssim_distance': 1 - np.mean(ssim_scores),
        'individual_scores': ssim_scores
    }
    
    print("  Extracting ResNet features...")
    resnet_features = extract_resnet_features(images)
    
    print("  Calculating feature diversity...")
    pca = PCA(n_components=min(10, len(resnet_features)-1))
    pca_features = pca.fit_transform(resnet_features)
    feature_diversity = np.mean(pca.explained_variance_ratio_)
    
    return {
        'lpips': lpips_stats,
        'pixel': pixel_stats,
        'ssim': ssim_stats,
        'feature_diversity': float(feature_diversity)
    }

def calculate_lpips_diversity(images):
    """计算图像的LPIPS多样性"""
    lpips_fn = lpips.LPIPS(net='alex').cuda()
    
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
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
    
    if lpips_scores:
        return {
            'mean_lpips': np.mean(lpips_scores),
            'std_lpips': np.std(lpips_scores),
            'individual_scores': lpips_scores
        }
    else:
        return {'mean_lpips': 0.0, 'std_lpips': 0.0, 'individual_scores': []}

def calculate_pixel_diversity(images):
    """计算像素级多样性"""
    image_arrays = []
    for img in images:
        img_array = np.array(img.resize((256, 256))).astype(np.float32) / 255.0
        image_arrays.append(img_array.flatten())
    
    image_matrix = np.array(image_arrays)
    
    similarity_matrix = cosine_similarity(image_matrix)
    
    n = len(images)
    if n < 2:
        return {'mean_cosine_distance': 0.0, 'std_cosine_distance': 0.0}
    
    triu_indices = np.triu_indices(n, k=1)
    similarities = similarity_matrix[triu_indices]
    distances = 1 - similarities
    
    return {
        'mean_cosine_distance': np.mean(distances),
        'std_cosine_distance': np.std(distances)
    }

def calculate_multiple_amplification_factors(base_image, variant_image, input_distance):
    """计算多种指标的放大系数"""
    # 1. LPIPS距离
    lpips_fn = lpips.LPIPS(net='alex').cuda()
    transform_lpips = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    base_tensor_lpips = transform_lpips(base_image).unsqueeze(0).cuda()
    variant_tensor_lpips = transform_lpips(variant_image).unsqueeze(0).cuda()
    
    with torch.no_grad():
        lpips_distance = lpips_fn(base_tensor_lpips, variant_tensor_lpips).item()
    
    # 2. SSIM距离
    base_gray = np.array(base_image.convert('L'))
    variant_gray = np.array(variant_image.convert('L'))
    ssim_score = ssim(base_gray, variant_gray, data_range=255)
    ssim_distance = 1 - ssim_score
    
    # 3. 像素余弦距离
    base_pixels = np.array(base_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
    variant_pixels = np.array(variant_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
    pixel_cosine_distance = 1 - cosine_similarity([base_pixels], [variant_pixels])[0][0]
    
    # 4. ResNet特征距离
    base_features = extract_resnet_features([base_image])
    variant_features = extract_resnet_features([variant_image])
    feature_cosine_distance = 1 - cosine_similarity(base_features, variant_features)[0][0]
    
    # 5. MSE距离
    base_array = np.array(base_image.resize((256, 256))).astype(np.float32) / 255.0
    variant_array = np.array(variant_image.resize((256, 256))).astype(np.float32) / 255.0
    mse_distance = np.mean((base_array - variant_array) ** 2)
    
    # 计算各种放大系数
    amplification_factors = {
        'lpips': lpips_distance / input_distance if input_distance > 0 else 0,
        'ssim': ssim_distance / input_distance if input_distance > 0 else 0,
        'pixel_cosine': pixel_cosine_distance / input_distance if input_distance > 0 else 0,
        'feature_cosine': feature_cosine_distance / input_distance if input_distance > 0 else 0,
        'mse': mse_distance / input_distance if input_distance > 0 else 0
    }
    
    output_distances = {
        'lpips': lpips_distance,
        'ssim': ssim_distance,
        'pixel_cosine': pixel_cosine_distance,
        'feature_cosine': feature_cosine_distance,
        'mse': mse_distance
    }
    
    return amplification_factors, output_distances

def load_amused_pipeline():
    """加载aMUSEd管道"""
    model_cache_dir = "/home/users/nus/ophv119/scratch/amused/amused_models"
    os.makedirs(model_cache_dir, exist_ok=True)
    
    print("Loading aMUSEd pipeline...")
    pipe = AmusedPipeline.from_pretrained(
        "amused/amused-512",
        variant="fp16",
        torch_dtype=torch.float16,
        cache_dir=model_cache_dir
    )
    pipe = pipe.to("cuda")
    
    return pipe

def run_amused_vq_latent_amplification_experiment():
    """实验一：测量aMUSEd通过对整个codebook扰动的多指标多样性放大能力"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/amused_res"
    img_dir = os.path.join(result_dir, "codebook_perturbation_images")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    pipe = load_amused_pipeline()
    prompt = "a red cat in realistic style"
    
    # 使用与SD相同的噪声范围
    base_seed = 42
    noise_scales = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]
    
    print(f"Testing prompt: '{prompt}'")
    print(f"Base seed: {base_seed}")
    print(f"Noise scales: {noise_scales}")
    
    # 保存原始codebook
    original_codebook = pipe.vqvae.quantize.embedding.weight.data.clone()
    codebook_size, embed_dim = original_codebook.shape
    
    print(f"Codebook shape: {codebook_size} x {embed_dim}")
    
    # 生成基础图像（使用原始codebook）并获取其latent表示
    generator_base = torch.Generator(device="cuda").manual_seed(base_seed)
    
    print("Generating base image with original codebook...")
    with torch.no_grad():
        base_image = pipe(
            prompt,
            num_inference_steps=12,
            guidance_scale=10.0,
            generator=generator_base,
            height=512,
            width=512
        ).images[0]
    
    base_image.save(os.path.join(img_dir, "base_image.png"))
    
    # 获取基础图像对应的latent表示
    processed_base = pipe.image_processor.preprocess(base_image)
    processed_base = processed_base.to(pipe.device, dtype=pipe.vqvae.dtype)
    
    with torch.no_grad():
        # 编码获取连续latent
        base_encoded = pipe.vqvae.encode(processed_base).latents
        base_quant_conv = pipe.vqvae.quant_conv(base_encoded)
        # 量化获得base latent表示
        base_quant, _, base_indices = pipe.vqvae.quantize(base_quant_conv)
    
    # 初始化结果数据
    results_data = []
    
    print("Generating images with perturbed codebooks...")
    for i, noise_scale in enumerate(noise_scales):
        print(f"Processing perturbation {i+1}/{len(noise_scales)} (noise_scale={noise_scale})")
        
        # 对整个codebook添加高斯噪声
        codebook_noise = torch.randn_like(original_codebook) * noise_scale
        perturbed_codebook = original_codebook + codebook_noise
        
        # 临时替换codebook
        pipe.vqvae.quantize.embedding.weight.data = perturbed_codebook
        
        # 使用相同的随机种子生成图像（确保其他因素一致）
        generator_perturbed = torch.Generator(device="cuda").manual_seed(base_seed)
        
        with torch.no_grad():
            perturbed_image = pipe(
                prompt,
                num_inference_steps=12,
                guidance_scale=10.0,
                generator=generator_perturbed,
                height=512,
                width=512
            ).images[0]
        
        perturbed_image.save(os.path.join(img_dir, f"codebook_perturbed_{noise_scale}.png"))
        
        # 获取扰动后图像对应的latent表示（使用扰动后的codebook）
        processed_perturbed = pipe.image_processor.preprocess(perturbed_image)
        processed_perturbed = processed_perturbed.to(pipe.device, dtype=pipe.vqvae.dtype)
        
        with torch.no_grad():
            # 编码获取连续latent
            perturbed_encoded = pipe.vqvae.encode(processed_perturbed).latents
            perturbed_quant_conv = pipe.vqvae.quant_conv(perturbed_encoded)
            # 量化获得perturbed latent表示
            perturbed_quant, _, perturbed_indices = pipe.vqvae.quantize(perturbed_quant_conv)
        
        # 计算输入距离（量化后的latent向量间的L2距离）
        input_distance = torch.norm(base_quant - perturbed_quant, p=2).item()
        
        # 恢复原始codebook
        pipe.vqvae.quantize.embedding.weight.data = original_codebook
        
        # 计算多种指标的输出距离和放大系数
        amplification_factors, output_distances = calculate_multiple_amplification_factors(
            base_image, perturbed_image, input_distance
        )
        
        # 记录结果
        results_data.append({
            'noise_scale': noise_scale,
            'input_distance': input_distance,
            'codebook_size': codebook_size,
            'embed_dim': embed_dim,
            'lpips_output': output_distances['lpips'],
            'lpips_amplification': amplification_factors['lpips'],
            'ssim_output': output_distances['ssim'], 
            'ssim_amplification': amplification_factors['ssim'],
            'pixel_cosine_output': output_distances['pixel_cosine'],
            'pixel_cosine_amplification': amplification_factors['pixel_cosine'],
            'feature_cosine_output': output_distances['feature_cosine'],
            'feature_cosine_amplification': amplification_factors['feature_cosine'],
            'mse_output': output_distances['mse'],
            'mse_amplification': amplification_factors['mse']
        })
        
        print(f"  Input distance (Quantized Latent L2): {input_distance:.6f}")
        print(f"  LPIPS Amplification: {amplification_factors['lpips']:.2f}")
        print(f"  SSIM Amplification: {amplification_factors['ssim']:.2f}")
        print(f"  Pixel Cosine Amplification: {amplification_factors['pixel_cosine']:.2f}")
        print(f"  ResNet Feature Amplification: {amplification_factors['feature_cosine']:.2f}")
        print(f"  MSE Amplification: {amplification_factors['mse']:.2f}")
    
    # 保存CSV结果
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(result_dir, "amused_codebook_perturbation_results.csv")
    df.to_csv(csv_path, index=False)
    
    # 计算并保存统计信息
    stats_data = []
    for metric in ['lpips', 'ssim', 'pixel_cosine', 'feature_cosine', 'mse']:
        amp_col = f'{metric}_amplification'
        stats_data.append({
            'metric': metric,
            'avg_amplification': df[amp_col].mean(),
            'std_amplification': df[amp_col].std(),
            'max_amplification': df[amp_col].max(),
            'min_amplification': df[amp_col].min(),
            'median_amplification': df[amp_col].median()
        })
    
    stats_df = pd.DataFrame(stats_data)
    stats_csv_path = os.path.join(result_dir, "amused_codebook_perturbation_stats.csv")
    stats_df.to_csv(stats_csv_path, index=False)
    
    print(f"\nCodebook perturbation results saved to: {csv_path}")
    print(f"Statistics saved to: {stats_csv_path}")
    print(f"Images saved to: {img_dir}")

def run_amused_text_embedding_amplification_experiment():
    """实验二：测量aMUSEd文本embedding的多指标多样性放大能力"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/amused_res"
    img_dir = os.path.join(result_dir, "text_embedding_amplification_images")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    pipe = load_amused_pipeline()
    prompt = "a red cat in realistic style"
    
    # 使用与SD相同的噪声范围
    base_seed = 42
    noise_scales = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]
    
    print(f"Testing prompt: '{prompt}'")
    print(f"Base seed: {base_seed}")
    print(f"Noise scales: {noise_scales}")
    
    # 获取基础的文本embeddings
    input_ids = pipe.tokenizer(
        [prompt],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=pipe.tokenizer.model_max_length,
    ).input_ids.to("cuda")

    with torch.no_grad():
        outputs = pipe.text_encoder(input_ids, return_dict=True, output_hidden_states=True)
        base_prompt_embeds = outputs.text_embeds
        base_encoder_hidden_states = outputs.hidden_states[-2]
    
    # 生成基础图像
    generator_base = torch.Generator(device="cuda").manual_seed(base_seed)
    
    print("Generating base image...")
    with torch.no_grad():
        base_image = pipe(
            prompt_embeds=base_prompt_embeds,
            encoder_hidden_states=base_encoder_hidden_states,
            num_inference_steps=12,
            guidance_scale=10.0,
            generator=generator_base,
            height=512,
            width=512
        ).images[0]
    
    base_image.save(os.path.join(img_dir, "base_image.png"))
    
    # 初始化结果数据
    results_data = []
    
    print("Generating perturbed text embedding images...")
    for i, noise_scale in enumerate(noise_scales):
        print(f"Processing perturbation {i+1}/{len(noise_scales)} (noise_scale={noise_scale})")
        
        # 对文本embeddings进行扰动
        prompt_perturbation = torch.randn_like(base_prompt_embeds) * noise_scale
        encoder_perturbation = torch.randn_like(base_encoder_hidden_states) * noise_scale
        
        perturbed_prompt_embeds = base_prompt_embeds + prompt_perturbation
        perturbed_encoder_hidden_states = base_encoder_hidden_states + encoder_perturbation
        
        # 计算输入距离（prompt_embeds和encoder_hidden_states的联合L2距离）
        prompt_distance = torch.norm(prompt_perturbation).item()
        encoder_distance = torch.norm(encoder_perturbation).item()
        input_distance = (prompt_distance + encoder_distance) / 2
        
        # 生成扰动图像
        with torch.no_grad():
            perturbed_image = pipe(
                prompt_embeds=perturbed_prompt_embeds,
                encoder_hidden_states=perturbed_encoder_hidden_states,
                num_inference_steps=12,
                guidance_scale=10.0,
                height=512,
                width=512
            ).images[0]
        
        perturbed_image.save(os.path.join(img_dir, f"text_perturbed_{noise_scale}.png"))
        
        # 计算多种指标的输出距离和放大系数
        amplification_factors, output_distances = calculate_multiple_amplification_factors(
            base_image, perturbed_image, input_distance
        )
        
        # 记录结果
        results_data.append({
            'noise_scale': noise_scale,
            'input_distance': input_distance,
            'lpips_output': output_distances['lpips'],
            'lpips_amplification': amplification_factors['lpips'],
            'ssim_output': output_distances['ssim'], 
            'ssim_amplification': amplification_factors['ssim'],
            'pixel_cosine_output': output_distances['pixel_cosine'],
            'pixel_cosine_amplification': amplification_factors['pixel_cosine'],
            'feature_cosine_output': output_distances['feature_cosine'],
            'feature_cosine_amplification': amplification_factors['feature_cosine'],
            'mse_output': output_distances['mse'],
            'mse_amplification': amplification_factors['mse']
        })
        
        print(f"  Input distance: {input_distance:.6f}")
        print(f"  LPIPS Amplification: {amplification_factors['lpips']:.2f}")
        print(f"  SSIM Amplification: {amplification_factors['ssim']:.2f}")
        print(f"  Pixel Cosine Amplification: {amplification_factors['pixel_cosine']:.2f}")
        print(f"  ResNet Feature Amplification: {amplification_factors['feature_cosine']:.2f}")
        print(f"  MSE Amplification: {amplification_factors['mse']:.2f}")
    
    # 保存CSV结果
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(result_dir, "amused_text_embedding_amplification_results.csv")
    df.to_csv(csv_path, index=False)
    
    # 计算并保存统计信息
    stats_data = []
    for metric in ['lpips', 'ssim', 'pixel_cosine', 'feature_cosine', 'mse']:
        amp_col = f'{metric}_amplification'
        stats_data.append({
            'metric': metric,
            'avg_amplification': df[amp_col].mean(),
            'std_amplification': df[amp_col].std(),
            'max_amplification': df[amp_col].max(),
            'min_amplification': df[amp_col].min(),
            'median_amplification': df[amp_col].median()
        })
    
    stats_df = pd.DataFrame(stats_data)
    stats_csv_path = os.path.join(result_dir, "amused_text_embedding_amplification_stats.csv")
    stats_df.to_csv(stats_csv_path, index=False)
    
    print(f"\nText embedding results saved to: {csv_path}")
    print(f"Statistics saved to: {stats_csv_path}")
    print(f"Images saved to: {img_dir}")

def run_amused_quantized_latent_perturbation_experiment():
    """实验三：测量在UVit iterative inference最后一步结果进入VQ decoder前添加噪声的影响"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/amused_res"
    img_dir = os.path.join(result_dir, "quantized_latent_perturbation_images")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    pipe = load_amused_pipeline()
    prompt = "a red cat in realistic style"
    
    # 使用与SD相同的噪声范围
    base_seed = 42
    noise_scales = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]
    
    print(f"Testing prompt: '{prompt}'")
    print(f"Base seed: {base_seed}")
    print(f"Noise scales: {noise_scales}")
    
    # 获取文本embeddings
    with torch.no_grad():
        input_ids = pipe.tokenizer(
            [prompt],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=pipe.tokenizer.model_max_length,
        ).input_ids.to(pipe.device)
        
        outputs = pipe.text_encoder(input_ids, return_dict=True, output_hidden_states=True)
        prompt_embeds = outputs.text_embeds
        encoder_hidden_states = outputs.hidden_states[-2]
        
        # 设置微条件
        height, width = 512, 512
        micro_conds = torch.tensor(
            [width, height, 0, 0, 6],
            device=pipe.device,
            dtype=encoder_hidden_states.dtype,
        ).unsqueeze(0)

    # 运行完整的UVit iterative inference获得最终token indices
    print("Running complete UVit iterative inference to get final tokens...")
    generator_base = torch.Generator(device="cuda").manual_seed(base_seed)
    
    with torch.no_grad():
        # 初始化latents（mask tokens）
        shape = (1, height // pipe.vae_scale_factor, width // pipe.vae_scale_factor)
        latents = torch.full(
            shape, pipe.scheduler.config.mask_token_id, dtype=torch.long, device=pipe.device
        )
        
        # 设置scheduler
        pipe.scheduler.set_timesteps(12, temperature=(2, 0), device=pipe.device)
        
        # 完整的iterative inference过程
        for i, timestep in enumerate(pipe.scheduler.timesteps):
            print(f"  UVit inference step {i+1}/12")
            model_output = pipe.transformer(
                latents,
                micro_conds=micro_conds,
                pooled_text_emb=prompt_embeds,
                encoder_hidden_states=encoder_hidden_states,
            )
            
            latents = pipe.scheduler.step(
                model_output=model_output,
                timestep=timestep,
                sample=latents,
                generator=generator_base,
            ).prev_sample
        
        # 现在latents包含了UVit推理完成后的最终token indices
        final_token_indices = latents.clone()
    
    print(f"Final token indices shape: {final_token_indices.shape}")
    print(f"Token indices range: {final_token_indices.min().item()} - {final_token_indices.max().item()}")
    print(f"Codebook size: {pipe.vqvae.quantize.embedding.weight.shape[0]}")
    
    # 生成基础图像（无噪声）- 使用标准的VQ decoder调用
    print("Generating base image (no noise)...")
    with torch.no_grad():
        # 检查是否需要upcast
        needs_upcasting = pipe.vqvae.dtype == torch.float16 and pipe.vqvae.config.force_upcast
        
        if needs_upcasting:
            pipe.vqvae.float()
        
        # 使用VQModel标准的decode方法
        decoded_output = pipe.vqvae.decode(
            final_token_indices,
            force_not_quantize=True,
            shape=(1, height // pipe.vae_scale_factor, width // pipe.vae_scale_factor, pipe.vqvae.config.latent_channels),
        )
        
        # 确保输出在有效范围内
        base_decoded = decoded_output.sample.clamp(0, 1)
        
        # 检查是否有无效值
        if torch.isnan(base_decoded).any() or torch.isinf(base_decoded).any():
            print("Warning: Invalid values detected in base decoded output!")
            base_decoded = torch.nan_to_num(base_decoded, nan=0.0, posinf=1.0, neginf=0.0)
        
        base_image = pipe.image_processor.postprocess(base_decoded, output_type="pil")[0]
        
        if needs_upcasting:
            pipe.vqvae.half()
    
    base_image.save(os.path.join(img_dir, "base_image.png"))
    print(f"Base image saved, size: {base_image.size}")
    
    # 初始化结果数据
    results_data = []
    
    print("Generating images with noise added before VQ decoder...")
    for i, noise_scale in enumerate(noise_scales):
        print(f"Processing perturbation {i+1}/{len(noise_scales)} (noise_scale={noise_scale})")
        
        # 将token indices转换为对应的codebook embeddings
        with torch.no_grad():
            # 获取最终token indices对应的量化embeddings
            final_embeddings = pipe.vqvae.quantize.embedding(final_token_indices)
            
            # 对这些embeddings添加高斯噪声 - 确保数据类型一致
            embedding_perturbation = torch.randn_like(final_embeddings, dtype=final_embeddings.dtype) * noise_scale
            noisy_embeddings = final_embeddings + embedding_perturbation
            
            # 计算输入距离（embedding space中的L2距离）
            input_distance = torch.norm(embedding_perturbation).item()
            
            print(f"  Embedding shape: {noisy_embeddings.shape}")
            print(f"  Embedding dtype: {noisy_embeddings.dtype}")
            print(f"  Embedding value range: [{noisy_embeddings.min().item():.4f}, {noisy_embeddings.max().item():.4f}]")
            
            # 将noisy embeddings转换为正确的格式给VQ decoder
            batch_size, height_tokens, width_tokens, embed_dim = noisy_embeddings.shape
            
            # 转换为[batch_size, embed_dim, height, width]格式
            noisy_embeddings_conv = noisy_embeddings.permute(0, 3, 1, 2).contiguous()
            
            # 确保数据类型与模型一致
            print(f"  VQModel dtype: {pipe.vqvae.dtype}")
            print(f"  post_quant_conv weight dtype: {pipe.vqvae.post_quant_conv.weight.dtype}")
            print(f"  noisy_embeddings_conv dtype: {noisy_embeddings_conv.dtype}")
            
            # 检查是否需要upcast
            needs_upcasting = pipe.vqvae.dtype == torch.float16 and pipe.vqvae.config.force_upcast
            
            if needs_upcasting:
                pipe.vqvae.float()
                # 转换输入为float32
                noisy_embeddings_conv = noisy_embeddings_conv.float()
            else:
                # 确保输入与模型dtype匹配
                noisy_embeddings_conv = noisy_embeddings_conv.to(pipe.vqvae.dtype)
            
            # 通过post_quant_conv和decoder
            noisy_post_quant = pipe.vqvae.post_quant_conv(noisy_embeddings_conv)
            
            # 准备decoder的输入
            decoder_input = noisy_post_quant
            quant_input = noisy_embeddings_conv if pipe.vqvae.config.norm_type == "spatial" else None
            
            noisy_decoded = pipe.vqvae.decoder(decoder_input, quant_input)
            
            # 后处理生成最终图像
            noisy_array = noisy_decoded.clamp(0, 1)
            
            # 检查是否有无效值
            if torch.isnan(noisy_array).any() or torch.isinf(noisy_array).any():
                print(f"  Warning: Invalid values detected in noisy decoded output for scale {noise_scale}!")
                noisy_array = torch.nan_to_num(noisy_array, nan=0.0, posinf=1.0, neginf=0.0)
            
            noisy_image = pipe.image_processor.postprocess(noisy_array, output_type="pil")[0]
            
            if needs_upcasting:
                pipe.vqvae.half()
        
        noisy_image.save(os.path.join(img_dir, f"noisy_decoder_input_{noise_scale}.png"))
        print(f"  Noisy image saved, size: {noisy_image.size}")
        
        # 计算多种指标的输出距离和放大系数
        amplification_factors, output_distances = calculate_multiple_amplification_factors(
            base_image, noisy_image, input_distance
        )
        
        # 记录结果
        results_data.append({
            'noise_scale': noise_scale,
            'input_distance': input_distance,
            'final_tokens_shape': str(list(final_token_indices.shape)),
            'embedding_shape': str(list(final_embeddings.shape)),
            'lpips_output': output_distances['lpips'],
            'lpips_amplification': amplification_factors['lpips'],
            'ssim_output': output_distances['ssim'], 
            'ssim_amplification': amplification_factors['ssim'],
            'pixel_cosine_output': output_distances['pixel_cosine'],
            'pixel_cosine_amplification': amplification_factors['pixel_cosine'],
            'feature_cosine_output': output_distances['feature_cosine'],
            'feature_cosine_amplification': amplification_factors['feature_cosine'],
            'mse_output': output_distances['mse'],
            'mse_amplification': amplification_factors['mse']
        })
        
        print(f"  Input distance (Embedding L2): {input_distance:.6f}")
        print(f"  LPIPS Amplification: {amplification_factors['lpips']:.2f}")
        print(f"  SSIM Amplification: {amplification_factors['ssim']:.2f}")
        print(f"  Pixel Cosine Amplification: {amplification_factors['pixel_cosine']:.2f}")
        print(f"  ResNet Feature Amplification: {amplification_factors['feature_cosine']:.2f}")
        print(f"  MSE Amplification: {amplification_factors['mse']:.2f}")
    
    # 保存CSV结果
    df = pd.DataFrame(results_data)
    csv_path = os.path.join(result_dir, "amused_decoder_input_noise_results.csv")
    df.to_csv(csv_path, index=False)
    
    # 计算并保存统计信息
    stats_data = []
    for metric in ['lpips', 'ssim', 'pixel_cosine', 'feature_cosine', 'mse']:
        amp_col = f'{metric}_amplification'
        stats_data.append({
            'metric': metric,
            'avg_amplification': df[amp_col].mean(),
            'std_amplification': df[amp_col].std(),
            'max_amplification': df[amp_col].max(),
            'min_amplification': df[amp_col].min(),
            'median_amplification': df[amp_col].median()
        })
    
    stats_df = pd.DataFrame(stats_data)
    stats_csv_path = os.path.join(result_dir, "amused_decoder_input_noise_stats.csv")
    stats_df.to_csv(stats_csv_path, index=False)
    
    print(f"\nDecoder input noise results saved to: {csv_path}")
    print(f"Statistics saved to: {stats_csv_path}")
    print(f"Images saved to: {img_dir}")

def calculate_image_quality_metrics(images):
    """计算图像质量指标 - 包括FID和清晰度"""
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

def run_codebook_subset_diversity_experiment():
    """实验四：测试不同codebook子集大小对生成多样性的影响"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/amused_res"
    img_dir = os.path.join(result_dir, "codebook_subset_images")
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)

    pipe = load_amused_pipeline()
    prompt = "a red cat in realistic style"
    subset_ratios = [1.0, 0.75, 0.5, 0.25, 0.125]
    num_samples_per_subset = 50
    
    print(f"Testing prompt: '{prompt}'")
    print(f"Subset ratios: {subset_ratios}")
    print(f"Samples per subset: {num_samples_per_subset}")
    
    # 生成参考图像用于FID计算
    print("Generating reference images for FID calculation...")
    reference_images = []
    for i in range(20):
        seed = 1000 + i
        generator = torch.Generator(device="cuda").manual_seed(seed)
        ref_image = pipe(prompt, num_inference_steps=12, guidance_scale=10.0, generator=generator, height=512, width=512).images[0]
        reference_images.append(ref_image)
    
    reference_quality = calculate_image_quality_metrics(reference_images)
    reference_features = reference_quality['inception_features']
    
    # 获取codebook进行聚类
    total_codes = pipe.vqvae.quantize.embedding.weight.shape[0]
    original_embedding = pipe.vqvae.quantize.embedding.weight.data.clone()
    
    print(f"Original codebook size: {total_codes}")
    
    # 预计算K-means聚类
    print("Computing K-means clustering for codebook...")
    codebook_cpu = original_embedding.detach().cpu().numpy()
    
    kmeans_centers = {}
    for ratio in subset_ratios:
        if ratio < 1.0:
            n_clusters = int(total_codes * ratio)
            print(f"  Computing K-means for ratio {ratio:.1%} ({n_clusters} clusters)...")
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(codebook_cpu)
            kmeans_centers[ratio] = kmeans.cluster_centers_
    
    # 测试随机和聚类两种方法
    methods = ['random', 'kmeans']
    all_results = []
    
    for method in methods:
        print(f"\n=== Testing method: {method.upper()} ===")
        
        for subset_ratio in subset_ratios:
            print(f"Testing subset ratio: {subset_ratio:.1%}")
            
            if subset_ratio < 1.0:
                subset_size = int(total_codes * subset_ratio)
                
                if method == 'random':
                    # 随机选择子集
                    subset_indices = torch.randperm(total_codes, device=pipe.device)[:subset_size]
                    restricted_embedding = original_embedding.clone()
                    mask = torch.ones(total_codes, dtype=torch.bool, device=pipe.device)
                    mask[subset_indices] = False
                    # 将未选中的embedding设置为很大的值，使其不太可能被选择
                    restricted_embedding[mask] = restricted_embedding[mask] + 1000.0
                    
                elif method == 'kmeans':
                    # 使用K-means聚类中心作为子集
                    cluster_centers = kmeans_centers[subset_ratio]
                    cluster_centers_tensor = torch.from_numpy(cluster_centers).to(original_embedding.device, original_embedding.dtype)
                    
                    # 找到每个聚类中心最近的原始codebook条目
                    distances = torch.cdist(cluster_centers_tensor, original_embedding)
                    closest_indices = torch.argmin(distances, dim=1)
                    
                    restricted_embedding = original_embedding.clone()
                    mask = torch.ones(total_codes, dtype=torch.bool, device=pipe.device)
                    mask[closest_indices] = False
                    restricted_embedding[mask] = restricted_embedding[mask] + 1000.0
                
                pipe.vqvae.quantize.embedding.weight.data = restricted_embedding
            else:
                subset_size = total_codes
            
            # 生成样本
            print(f"  Generating {num_samples_per_subset} images...")
            generated_images = []
            for i in range(num_samples_per_subset):
                seed = 42 + i
                generator = torch.Generator(device="cuda").manual_seed(seed)
                image = pipe(prompt, num_inference_steps=12, guidance_scale=10.0, generator=generator, height=512, width=512).images[0]
                generated_images.append(image)
            
            # 计算多样性指标
            print("  Calculating diversity metrics...")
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
            ssim_distance = 1 - np.mean(ssim_scores) if ssim_scores else 0
            
            # 特征多样性
            resnet_features = extract_resnet_features(generated_images)
            if len(resnet_features) > 1:
                pca = PCA(n_components=min(10, len(resnet_features)-1))
                pca_features = pca.fit_transform(resnet_features)
                feature_diversity = np.mean(pca.explained_variance_ratio_)
            else:
                feature_diversity = 0.0
            
            # 计算质量指标
            print("  Calculating quality metrics...")
            quality_metrics = calculate_image_quality_metrics(generated_images)
            generated_features = quality_metrics['inception_features']
            
            # 计算FID分数
            fid_score = calculate_fid_score(reference_features, generated_features)
            
            # 存储结果
            all_results.append({
                'method': method,
                'subset_ratio': subset_ratio,
                'subset_size': subset_size,
                'lpips_diversity': lpips_stats['mean_lpips'],
                'pixel_cosine_distance': pixel_stats['mean_cosine_distance'],
                'ssim_distance': ssim_distance,
                'feature_space_diversity': feature_diversity,
                'fid_score': fid_score,
                'mean_sharpness': quality_metrics['mean_sharpness']
            })
            
            print(f"    LPIPS: {lpips_stats['mean_lpips']:.4f}")
            print(f"    FID: {fid_score:.2f}")
            print(f"    Feature diversity: {feature_diversity:.4f}")
            
            # 保存几张代表性图片
            if subset_ratio in [1.0, 0.5, 0.125]:
                for idx in range(min(3, len(generated_images))):
                    generated_images[idx].save(os.path.join(img_dir, f"{method}_subset_{subset_ratio}_sample_{idx}.png"))
            
            # 恢复原始embedding
            pipe.vqvae.quantize.embedding.weight.data = original_embedding
    
    # 保存CSV结果
    print("\nSaving results...")
    df = pd.DataFrame(all_results)
    csv_path = os.path.join(result_dir, "amused_codebook_subset_results.csv")
    df.to_csv(csv_path, index=False)
    
    # 计算并保存统计信息
    stats_data = []
    for method in methods:
        method_data = df[df['method'] == method]
        for metric in ['lpips_diversity', 'fid_score', 'feature_space_diversity']:
            stats_data.append({
                'method': method,
                'metric': metric,
                'avg_value': method_data[metric].mean(),
                'std_value': method_data[metric].std(),
                'max_value': method_data[metric].max(),
                'min_value': method_data[metric].min(),
                'median_value': method_data[metric].median()
            })
    
    stats_df = pd.DataFrame(stats_data)
    stats_csv_path = os.path.join(result_dir, "amused_codebook_subset_stats.csv")
    stats_df.to_csv(stats_csv_path, index=False)
    
    print(f"Codebook subset experiment results saved to: {csv_path}")
    print(f"Statistics saved to: {stats_csv_path}")
    print(f"Sample images saved to: {img_dir}")

if __name__ == "__main__":
    """运行完整的aMUSEd实验：VQ latent扰动 + 文本embedding扰动 + 量化后latent扰动 + codebook子集多样性"""
    # print("=" * 60)
    # print("EXPERIMENT 1: aMUSEd VQ LATENT AMPLIFICATION")
    # print("=" * 60)
    # run_amused_vq_latent_amplification_experiment()
    
    # print("\n" + "=" * 60)
    # print("EXPERIMENT 2: aMUSEd TEXT EMBEDDING AMPLIFICATION")
    # print("=" * 60)
    # run_amused_text_embedding_amplification_experiment()
    
    # print("\n" + "=" * 60)
    # print("EXPERIMENT 3: aMUSEd QUANTIZED LATENT PERTURBATION")
    # print("=" * 60)
    # run_amused_quantized_latent_perturbation_experiment()
    
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: CODEBOOK SUBSET DIVERSITY")
    print("=" * 60)
    run_codebook_subset_diversity_experiment()
    
    print("\n" + "=" * 60)
    print("ALL aMUSEd EXPERIMENTS COMPLETED")
    print("=" * 60)