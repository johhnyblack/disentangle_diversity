import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline
import numpy as np
from PIL import Image
import lpips
from torchvision import transforms
import os
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from skimage.metrics import structural_similarity as ssim
import torchvision.models as models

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

def run_sd_diversity_experiment():
    result_dir = "/home/users/nus/ophv119/scratch/amused/sd_res"
    img_dir = os.path.join(result_dir, "images")
    model_cache_dir = "/home/users/nus/ophv119/scratch/amused/sd_models"
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(model_cache_dir, exist_ok=True)

    print("Loading Stable Diffusion pipeline...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16,
        use_safetensors=True,
        cache_dir=model_cache_dir,
        safety_checker=None,  # 禁用NSFW检测器
        requires_safety_checker=False
    )
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    pipe.enable_model_cpu_offload()

    prompt = "a red cat in realistic style"
    
    # 减少生成的图像数量以节省时间
    seeds = [42, 123, 456, 789, 1024, 1337, 2048, 3141, 4567, 8910]
    
    print(f"Testing prompt: '{prompt}'")
    print(f"Generating {len(seeds)} images with different seeds")
    
    # 生成所有图像
    print("Generating images with different seeds...")
    all_images = []
    
    for i, seed in enumerate(seeds):
        print(f"Generating image {i+1}/{len(seeds)} (seed={seed})")
        
        # 设置随机种子
        generator = torch.Generator(device="cuda").manual_seed(seed)
        
        # 生成图像 - 使用更少的推理步数以节省时间
        with torch.no_grad():
            image = pipe(
                prompt, 
                num_inference_steps=20,  # 减少推理步数
                guidance_scale=7.5,
                generator=generator,
                height=512,
                width=512
            ).images[0]
        
        all_images.append(image)
        
        # 保存图像
        image.save(os.path.join(img_dir, f"seed_{seed}.png"))
    
    print(f"Generated {len(all_images)} total images")
    
    # 计算综合多样性指标
    print("Calculating comprehensive diversity metrics...")
    diversity_stats = calculate_comprehensive_diversity(all_images)
    
    # 创建结果文件
    result_file = open(os.path.join(result_dir, "sd_diversity_results.txt"), "w")
    result_file.write(f"STABLE DIFFUSION RANDOM SEED DIVERSITY EXPERIMENT\n")
    result_file.write(f"================================================\n\n")
    result_file.write(f"Prompt: {prompt}\n")
    result_file.write(f"Seeds tested: {seeds}\n")
    result_file.write(f"Total images generated: {len(all_images)}\n")
    result_file.write(f"Model: CompVis/stable-diffusion-v1-4\n")
    result_file.write(f"Model cache directory: {model_cache_dir}\n")
    result_file.write(f"Resolution: 512x512\n")
    result_file.write(f"Inference steps: 20\n")
    result_file.write(f"Guidance scale: 7.5\n\n")
    
    # 输出和保存多样性结果
    print(f"\n=== SD DIVERSITY RESULTS ===")
    print(f"LPIPS diversity: {diversity_stats['lpips']['mean_lpips']:.4f} ± {diversity_stats['lpips']['std_lpips']:.4f}")
    print(f"Pixel diversity: {diversity_stats['pixel']['mean_cosine_distance']:.4f} ± {diversity_stats['pixel']['std_cosine_distance']:.4f}")
    print(f"SSIM distance: {diversity_stats['ssim']['mean_ssim_distance']:.4f} ± {diversity_stats['ssim']['std_ssim']:.4f}")
    print(f"Feature diversity: {diversity_stats['feature_diversity']:.4f}")
    
    result_file.write(f"=== DIVERSITY METRICS ===\n")
    result_file.write(f"LPIPS Diversity: {diversity_stats['lpips']['mean_lpips']:.4f} ± {diversity_stats['lpips']['std_lpips']:.4f}\n")
    result_file.write(f"Pixel Cosine Distance: {diversity_stats['pixel']['mean_cosine_distance']:.4f} ± {diversity_stats['pixel']['std_cosine_distance']:.4f}\n")
    result_file.write(f"SSIM Distance: {diversity_stats['ssim']['mean_ssim_distance']:.4f} ± {diversity_stats['ssim']['std_ssim']:.4f}\n")
    result_file.write(f"Feature Space Diversity: {diversity_stats['feature_diversity']:.4f}\n\n")
    
    # 添加详细的LPIPS分数分布信息
    lpips_scores = diversity_stats['lpips']['individual_scores']
    result_file.write(f"=== DETAILED STATISTICS ===\n")
    result_file.write(f"LPIPS Scores Distribution:\n")
    result_file.write(f"  Min: {np.min(lpips_scores):.4f}\n")
    result_file.write(f"  Max: {np.max(lpips_scores):.4f}\n")
    result_file.write(f"  Median: {np.median(lpips_scores):.4f}\n")
    result_file.write(f"  25th percentile: {np.percentile(lpips_scores, 25):.4f}\n")
    result_file.write(f"  75th percentile: {np.percentile(lpips_scores, 75):.4f}\n")
    
    result_file.close()
    
    print(f"\nResults saved to sd_diversity_results.txt")
    print(f"Images saved to {img_dir}")
    print(f"Saved {len(seeds)} images with different seeds")

def run_unet_amplification_experiment():
    """实验二：测量U-Net的多指标多样性放大能力"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/sd_res"
    img_dir = os.path.join(result_dir, "amplification_images")
    model_cache_dir = "/home/users/nus/ophv119/scratch/amused/sd_models"
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(model_cache_dir, exist_ok=True)

    print("Loading Stable Diffusion pipeline for amplification experiment...")
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16,
        use_safetensors=True,
        cache_dir=model_cache_dir,
        safety_checker=None,
        requires_safety_checker=False
    )
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    pipe.enable_model_cpu_offload()

    prompt = "a red cat in realistic style"
    
    # 设置基础种子和扰动强度 - 使用与aMUSEd类似的噪声范围
    base_seed = 42
    noise_scales = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5]
    
    print(f"Testing prompt: '{prompt}'")
    print(f"Base seed: {base_seed}")
    print(f"Noise scales: {noise_scales}")
    
    # 生成基础噪声
    generator_base = torch.Generator(device="cuda").manual_seed(base_seed)
    noise_base = torch.randn((1, 4, 64, 64), generator=generator_base, device="cuda", dtype=torch.float16)
    
    # 生成基础图像
    print("Generating base image...")
    with torch.no_grad():
        base_image = pipe(
            prompt,
            num_inference_steps=20,
            guidance_scale=7.5,
            latents=noise_base,
            height=512,
            width=512
        ).images[0]
    
    base_image.save(os.path.join(img_dir, "base_image.png"))
    
    # 存储所有图像和数据
    all_images = [base_image]
    input_distances = [0.0]
    
    # 初始化多种指标的数据存储
    amplification_data = {
        'lpips': [],
        'ssim': [],
        'pixel_cosine': [],
        'feature_cosine': [],
        'mse': []
    }
    
    output_distance_data = {
        'lpips': [],
        'ssim': [],
        'pixel_cosine': [],
        'feature_cosine': [],
        'mse': []
    }
    
    print("Generating perturbed images...")
    for i, noise_scale in enumerate(noise_scales):
        print(f"Processing perturbation {i+1}/{len(noise_scales)} (noise_scale={noise_scale})")
        
        # 使用与aMUSEd相同的扰动逻辑：添加高斯噪声
        perturbation_noise = torch.randn_like(noise_base) * noise_scale
        noise_perturbed = noise_base + perturbation_noise
        
        # 计算输入距离（在潜在空间中）
        input_distance = torch.norm(perturbation_noise).item()
        input_distances.append(input_distance)
        
        # 生成扰动图像
        with torch.no_grad():
            perturbed_image = pipe(
                prompt,
                num_inference_steps=20,
                guidance_scale=7.5,
                latents=noise_perturbed,
                height=512,
                width=512
            ).images[0]
        
        all_images.append(perturbed_image)
        perturbed_image.save(os.path.join(img_dir, f"perturbed_{noise_scale}.png"))
        
        # 计算多种指标的输出距离和放大系数
        amplification_factors, output_distances = calculate_multiple_amplification_factors(
            base_image, perturbed_image, input_distance
        )
        
        # 存储数据
        for metric in amplification_data.keys():
            amplification_data[metric].append(amplification_factors[metric])
            output_distance_data[metric].append(output_distances[metric])
        
        print(f"  Input distance (Latent L2): {input_distance:.6f}")
        print(f"  LPIPS - Output: {output_distances['lpips']:.4f}, Amplification: {amplification_factors['lpips']:.2f}")
        print(f"  SSIM - Output: {output_distances['ssim']:.4f}, Amplification: {amplification_factors['ssim']:.2f}")
        print(f"  Pixel Cosine - Output: {output_distances['pixel_cosine']:.4f}, Amplification: {amplification_factors['pixel_cosine']:.2f}")
        print(f"  ResNet Feature - Output: {output_distances['feature_cosine']:.4f}, Amplification: {amplification_factors['feature_cosine']:.2f}")
        print(f"  MSE - Output: {output_distances['mse']:.6f}, Amplification: {amplification_factors['mse']:.2f}")
    
    # 计算所有图像的多样性指标
    print("Calculating comprehensive diversity metrics...")
    diversity_stats = calculate_comprehensive_diversity(all_images)
    
    # 计算各种指标的放大系数统计
    amplification_stats = {}
    for metric in amplification_data.keys():
        factors = amplification_data[metric]
        amplification_stats[metric] = {
            'avg': np.mean(factors),
            'std': np.std(factors),
            'max': np.max(factors),
            'min': np.min(factors),
            'median': np.median(factors)
        }
    
    # 保存结果
    result_file = open(os.path.join(result_dir, "unet_amplification_results.txt"), "w")
    result_file.write(f"U-NET MULTI-METRIC DIVERSITY AMPLIFICATION EXPERIMENT\n")
    result_file.write(f"===================================================\n\n")
    result_file.write(f"Prompt: {prompt}\n")
    result_file.write(f"Base seed: {base_seed}\n")
    result_file.write(f"Noise scales: {noise_scales}\n")
    result_file.write(f"Perturbation method: Additive Gaussian noise (same as aMUSEd)\n")
    result_file.write(f"Total images generated: {len(all_images)} (including base)\n\n")
    
    # 写入详细的放大系数分析
    result_file.write(f"=== MULTI-METRIC AMPLIFICATION ANALYSIS ===\n")
    result_file.write(f"Input Distance: Latent space L2 norm of perturbation\n")
    result_file.write(f"Output Distances and Amplification Factors:\n")
    result_file.write(f"  - LPIPS: Learned Perceptual Image Patch Similarity\n")
    result_file.write(f"  - SSIM: Structural Similarity Index (converted to distance)\n")
    result_file.write(f"  - Pixel Cosine: Cosine distance between flattened pixels\n")
    result_file.write(f"  - ResNet Feature: Cosine distance between ResNet-50 features\n")
    result_file.write(f"  - MSE: Mean Squared Error between pixel values\n\n")
    
    for i, noise_scale in enumerate(noise_scales):
        result_file.write(f"Noise Scale {noise_scale:.3f}:\n")
        result_file.write(f"  Input Distance (Latent L2): {input_distances[i+1]:.6f}\n")
        result_file.write(f"  LPIPS - Output: {output_distance_data['lpips'][i]:.6f}, Amplification: {amplification_data['lpips'][i]:.2f}\n")
        result_file.write(f"  SSIM - Output: {output_distance_data['ssim'][i]:.6f}, Amplification: {amplification_data['ssim'][i]:.2f}\n")
        result_file.write(f"  Pixel Cosine - Output: {output_distance_data['pixel_cosine'][i]:.6f}, Amplification: {amplification_data['pixel_cosine'][i]:.2f}\n")
        result_file.write(f"  ResNet Feature - Output: {output_distance_data['feature_cosine'][i]:.6f}, Amplification: {amplification_data['feature_cosine'][i]:.2f}\n")
        result_file.write(f"  MSE - Output: {output_distance_data['mse'][i]:.6f}, Amplification: {amplification_data['mse'][i]:.2f}\n\n")
    
    # 放大系数统计
    result_file.write(f"=== AMPLIFICATION STATISTICS BY METRIC ===\n")
    result_file.write(f"Amplification Factor = Output Distance / Input Distance\n\n")
    for metric in amplification_stats.keys():
        stats = amplification_stats[metric]
        metric_names = {
            'lpips': 'LPIPS (Perceptual Similarity)',
            'ssim': 'SSIM Distance (Structural Similarity)',
            'pixel_cosine': 'Pixel Cosine Distance',
            'feature_cosine': 'ResNet Feature Cosine Distance',
            'mse': 'Mean Squared Error'
        }
        result_file.write(f"{metric_names[metric]} Amplification:\n")
        result_file.write(f"  Average: {stats['avg']:.2f}\n")
        result_file.write(f"  Std: {stats['std']:.2f}\n")
        result_file.write(f"  Max: {stats['max']:.2f}\n")
        result_file.write(f"  Min: {stats['min']:.2f}\n")
        result_file.write(f"  Median: {stats['median']:.2f}\n\n")
    
    result_file.close()
    
    # 输出结果
    print(f"\n=== SD MULTI-METRIC AMPLIFICATION RESULTS ===")
    metric_names = {
        'lpips': 'LPIPS (Perceptual)',
        'ssim': 'SSIM Distance',
        'pixel_cosine': 'Pixel Cosine', 
        'feature_cosine': 'ResNet Feature',
        'mse': 'MSE'
    }
    for metric in amplification_stats.keys():
        stats = amplification_stats[metric]
        print(f"{metric_names[metric]} Amplification - Avg: {stats['avg']:.2f}, Max: {stats['max']:.2f}")
    
    print(f"\nAmplification results saved to unet_amplification_results.txt")
    print(f"Images saved to {img_dir}")

def run_complete_sd_experiments():
    """运行完整的SD实验：基础多样性 + U-Net放大能力"""
    print("=" * 60)
    print("EXPERIMENT 1: BASELINE DIVERSITY (Random Seeds)")
    print("=" * 60)
    run_sd_diversity_experiment()
    
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: U-NET AMPLIFICATION CAPABILITY")
    print("=" * 60)
    run_unet_amplification_experiment()
    
    print("\n" + "=" * 60)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 60)

if __name__ == "__main__":
    run_complete_sd_experiments()
