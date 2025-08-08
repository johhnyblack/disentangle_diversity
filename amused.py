import torch
import torch.nn.functional as F
from diffusers import AmusedPipeline
import numpy as np
from PIL import Image
import lpips
from torchvision import transforms
import os
from vq_analyzer import VQShrinkageAnalyzer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from skimage.metrics import structural_similarity as ssim
import torchvision.models as models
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
    """计算图像质量指标 - 只保留FID和清晰度"""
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

def run_unified_latent_experiment():
    """统一的latent扰动实验 - 使用与VQ-Diffusion相同的连续latent噪声方法"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/amused_res"
    model_cache_dir = "/home/users/nus/ophv119/scratch/amused/amused_models"
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(model_cache_dir, exist_ok=True)

    print("Loading aMUSEd pipeline...")
    pipe = AmusedPipeline.from_pretrained(
        "amused/amused-256", 
        variant="fp16", 
        torch_dtype=torch.float16,
        cache_dir=model_cache_dir
    )
    pipe = pipe.to("cuda")
    
    prompt = "a red cat in realistic style"
    noise_scales = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
    
    # 生成基础图像
    base_image = pipe(prompt, num_inference_steps=12, guidance_scale=10.0).images[0]
    base_image.save(os.path.join(result_dir, "base_image.png"))
    
    # 获取基础latent
    img_array = np.array(base_image).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor * 2.0 - 1.0
    img_tensor = img_tensor.to(pipe.device, dtype=pipe.vqvae.dtype)
    
    with torch.no_grad():
        base_latents = pipe.vqvae.encode(img_tensor).latents
    
    all_variant_images = []
    input_distances = []
    output_distance_data = {
        'lpips': [],
        'ssim': [],
        'pixel_cosine': [],
        'feature_cosine': [],
        'mse': []
    }
    
    lpips_fn = lpips.LPIPS(net='alex').cuda()
    transform_lpips = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    for i, noise_scale in enumerate(noise_scales):
        print(f"Processing noise scale {noise_scale}")
        
        # 在连续latent空间添加高斯噪声
        perturbation_noise = torch.randn_like(base_latents.float()) * noise_scale
        variant_latent = base_latents.float() + perturbation_noise
        variant_latent = variant_latent.to(base_latents.dtype)
        
        input_distance = torch.norm(perturbation_noise).item()
        input_distances.append(input_distance)
        
        # 解码生成图像
        with torch.no_grad():
            decoded = pipe.vqvae.decode(variant_latent, force_not_quantize=False).sample
            decoded = decoded.clip(0, 1)
            variant_image = pipe.image_processor.postprocess(decoded, "pil")[0]
        
        all_variant_images.append(variant_image)
        
        # 计算各种距离
        # LPIPS
        base_tensor_lpips = transform_lpips(base_image).unsqueeze(0).cuda()
        variant_tensor_lpips = transform_lpips(variant_image).unsqueeze(0).cuda()
        with torch.no_grad():
            lpips_distance = lpips_fn(base_tensor_lpips, variant_tensor_lpips).item()
        
        # SSIM
        base_gray = np.array(base_image.convert('L'))
        variant_gray = np.array(variant_image.convert('L'))
        ssim_score = ssim(base_gray, variant_gray, data_range=255)
        ssim_distance = 1 - ssim_score
        
        # 像素余弦距离
        base_pixels = np.array(base_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
        variant_pixels = np.array(variant_image.resize((256, 256))).flatten().astype(np.float32) / 255.0
        pixel_cosine_distance = 1 - cosine_similarity([base_pixels], [variant_pixels])[0][0]
        
        # ResNet特征距离
        base_features = extract_resnet_features([base_image])
        variant_features = extract_resnet_features([variant_image])
        feature_cosine_distance = 1 - cosine_similarity(base_features, variant_features)[0][0]
        
        # MSE距离
        base_array = np.array(base_image.resize((256, 256))).astype(np.float32) / 255.0
        variant_array = np.array(variant_image.resize((256, 256))).astype(np.float32) / 255.0
        mse_distance = np.mean((base_array - variant_array) ** 2)
        
        output_distance_data['lpips'].append(lpips_distance)
        output_distance_data['ssim'].append(ssim_distance)
        output_distance_data['pixel_cosine'].append(pixel_cosine_distance)
        output_distance_data['feature_cosine'].append(feature_cosine_distance)
        output_distance_data['mse'].append(mse_distance)
    
    # 保存CSV
    csv_file = os.path.join(result_dir, "unified_latent_experiment_results.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Noise Scale', 'Input Distance (Latent L2)', 'LPIPS', 'SSIM', 'Pixel Cosine', 'ResNet Feature', 'MSE'])
        
        for i, noise_scale in enumerate(noise_scales):
            writer.writerow([
                noise_scale,
                input_distances[i],
                output_distance_data['lpips'][i],
                output_distance_data['ssim'][i],
                output_distance_data['pixel_cosine'][i],
                output_distance_data['feature_cosine'][i],
                output_distance_data['mse'][i]
            ])
    
    print(f"Results saved to {csv_file}")

def run_codebook_subset_diversity_experiment():
    """测试不同codebook子集大小对生成多样性的影响 - 包括随机和K-means两种方法"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/amused_res"
    model_cache_dir = "/home/users/nus/ophv119/scratch/amused/amused_models"
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(model_cache_dir, exist_ok=True)

    pipe = AmusedPipeline.from_pretrained(
        "amused/amused-256", 
        variant="fp16", 
        torch_dtype=torch.float16,
        cache_dir=model_cache_dir
    )
    pipe = pipe.to("cuda")
    
    prompt = "a red cat in realistic style"
    subset_ratios = [1.0, 0.75, 0.5, 0.25, 0.125]
    num_samples_per_subset = 100
    
    # 生成参考图像用于FID计算 - 减少数量
    print("Generating reference images for FID calculation...")
    reference_images = []
    for i in range(20):  # 减少参考图像数量
        seed = 1000 + i
        generator = torch.Generator(device="cuda").manual_seed(seed)
        ref_image = pipe(prompt, num_inference_steps=12, guidance_scale=10.0, generator=generator).images[0]
        reference_images.append(ref_image)
    
    reference_quality = calculate_image_quality_metrics(reference_images)
    reference_features = reference_quality['inception_features']
    
    # 获取codebook进行K-means聚类
    total_codes = pipe.vqvae.quantize.embedding.weight.shape[0]
    original_embedding = pipe.vqvae.quantize.embedding.weight.data.clone()
    
    # 预计算K-means聚类
    print("Computing K-means clustering for codebook...")
    codebook_cpu = original_embedding.detach().cpu().numpy()
    
    kmeans_centers = {}
    for ratio in subset_ratios:
        if ratio < 1.0:
            n_clusters = int(total_codes * ratio)
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(codebook_cpu)
            kmeans_centers[ratio] = kmeans.cluster_centers_
    
    # 测试两种方法：随机和聚类
    methods = ['random', 'kmeans']
    all_results = {}
    
    for method in methods:
        print(f"Testing method: {method}")
        results = {}
        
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
            
            # 生成样本
            generated_images = []
            for i in range(num_samples_per_subset):
                seed = 42 + i
                generator = torch.Generator(device="cuda").manual_seed(seed)
                image = pipe(prompt, num_inference_steps=12, guidance_scale=10.0, generator=generator).images[0]
                generated_images.append(image)
            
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
            
            # 只保存第一张作为代表
            if subset_ratio in [1.0, 0.5, 0.125]:
                generated_images[0].save(os.path.join(result_dir, f"{method}_subset_{subset_ratio}_sample.png"))
            
            # 恢复原始embedding
            pipe.vqvae.quantize.embedding.weight.data = original_embedding
        
        all_results[method] = results
    
    # 保存两种方法的CSV结果
    for method, results in all_results.items():
        csv_file = os.path.join(result_dir, f"codebook_subset_{method}_results.csv")
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Method', 'Subset Ratio', 'LPIPS Diversity', 'Pixel Cosine Distance', 'SSIM Distance', 
                'Feature Space Diversity', 'FID Score', 'Mean Sharpness'
            ])
            
            for subset_ratio, result in results.items():
                writer.writerow([
                    method,
                    f"{subset_ratio:.1%}",
                    result['lpips_diversity'],
                    result['pixel_cosine_distance'],
                    result['ssim_distance'],
                    result['feature_space_diversity'],
                    result['fid_score'],
                    result['mean_sharpness']
                ])
    
    # 保存对比CSV
    comparison_csv = os.path.join(result_dir, "codebook_subset_comparison.csv")
    with open(comparison_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Subset Ratio', 'Random_LPIPS', 'KMeans_LPIPS', 'Random_FID', 'KMeans_FID',
            'Random_Feature_Diversity', 'KMeans_Feature_Diversity'
        ])
        
        for subset_ratio in subset_ratios:
            if subset_ratio in all_results['random'] and subset_ratio in all_results['kmeans']:
                writer.writerow([
                    f"{subset_ratio:.1%}",
                    all_results['random'][subset_ratio]['lpips_diversity'],
                    all_results['kmeans'][subset_ratio]['lpips_diversity'],
                    all_results['random'][subset_ratio]['fid_score'],
                    all_results['kmeans'][subset_ratio]['fid_score'],
                    all_results['random'][subset_ratio]['feature_space_diversity'],
                    all_results['kmeans'][subset_ratio]['feature_space_diversity']
                ])
    
    print(f"Results saved to {result_dir}")

def run_text_embedding_noise_experiment():
    """对相同的文本嵌入进行噪声扰动，查看生成样本的多样性"""
    result_dir = "/home/users/nus/ophv119/scratch/amused/amused_res"
    model_cache_dir = "/home/users/nus/ophv119/scratch/amused/amused_models"
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(model_cache_dir, exist_ok=True)

    print("Loading aMUSEd pipeline...")
    pipe = AmusedPipeline.from_pretrained(
        "amused/amused-256", 
        variant="fp16", 
        torch_dtype=torch.float16,
        cache_dir=model_cache_dir
    )
    pipe = pipe.to("cuda")
    
    prompt = "a red cat in realistic style"
    
    # 获取基础文本嵌入
    input_ids = pipe.tokenizer(
        [prompt],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=pipe.tokenizer.model_max_length,
    ).input_ids.to(pipe.device)
    
    with torch.no_grad():
        outputs = pipe.text_encoder(input_ids, return_dict=True, output_hidden_states=True)
        base_prompt_embeds = outputs.text_embeds
        base_encoder_hidden_states = outputs.hidden_states[-2]
    
    # 噪声强度
    noise_scales = [0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    num_samples_per_noise = 20
    
    results = {}
    
    for noise_scale in noise_scales:
        print(f"Processing noise scale: {noise_scale}")
        
        generated_images = []
        
        for i in range(num_samples_per_noise):
            if noise_scale == 0:
                # 无噪声情况
                noisy_prompt_embeds = base_prompt_embeds
                noisy_encoder_hidden_states = base_encoder_hidden_states
            else:
                # 在文本嵌入上添加高斯噪声
                prompt_noise = torch.randn_like(base_prompt_embeds.float()) * noise_scale
                encoder_noise = torch.randn_like(base_encoder_hidden_states.float()) * noise_scale
                
                noisy_prompt_embeds = base_prompt_embeds + prompt_noise.to(base_prompt_embeds.dtype)
                noisy_encoder_hidden_states = base_encoder_hidden_states + encoder_noise.to(base_encoder_hidden_states.dtype)
            
            # 生成图像
            with torch.no_grad():
                # 设置微调参数
                micro_conds = torch.tensor(
                    [256, 256, 0, 0, 6], 
                    device=pipe.device, 
                    dtype=noisy_encoder_hidden_states.dtype
                ).unsqueeze(0)
                
                # 初始化latents
                shape = (1, 256 // pipe.vae_scale_factor, 256 // pipe.vae_scale_factor)
                latents = torch.full(
                    shape, pipe.scheduler.config.mask_token_id, 
                    dtype=torch.long, device=pipe.device
                )
                
                # 设置调度器
                pipe.scheduler.set_timesteps(12, (2, 0), pipe.device)
                
                # 生成过程
                for timestep in pipe.scheduler.timesteps:
                    model_output = pipe.transformer(
                        latents,
                        micro_conds=micro_conds,
                        pooled_text_emb=noisy_prompt_embeds,
                        encoder_hidden_states=noisy_encoder_hidden_states,
                    )
                    
                    latents = pipe.scheduler.step(
                        model_output=model_output,
                        timestep=timestep,
                        sample=latents,
                    ).prev_sample
                
                # 解码
                output = pipe.vqvae.decode(
                    latents,
                    force_not_quantize=True,
                    shape=(1, 256 // pipe.vae_scale_factor, 256 // pipe.vae_scale_factor, pipe.vqvae.config.latent_channels),
                ).sample.clip(0, 1)
                
                image = pipe.image_processor.postprocess(output, "pil")[0]
                generated_images.append(image)
        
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
        
        results[noise_scale] = {
            'lpips_diversity': lpips_stats['mean_lpips'],
            'pixel_cosine_distance': pixel_stats['mean_cosine_distance'],
            'ssim_distance': ssim_distance,
            'feature_space_diversity': feature_diversity,
            'mean_sharpness': quality_metrics['mean_sharpness']
        }
        
        # 保存几张代表性图片
        if noise_scale in [0, 0.01, 0.05, 0.1, 0.2]:
            for idx in range(min(3, len(generated_images))):
                generated_images[idx].save(os.path.join(result_dir, f"text_noise_{noise_scale}_sample_{idx}.png"))
    
    # 保存CSV结果
    csv_file = os.path.join(result_dir, "text_embedding_noise_diversity_results.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Noise Scale', 'LPIPS Diversity', 'Pixel Cosine Distance', 'SSIM Distance', 
            'Feature Space Diversity', 'Mean Sharpness'
        ])
        
        for noise_scale, result in results.items():
            writer.writerow([
                noise_scale,
                result['lpips_diversity'],
                result['pixel_cosine_distance'],
                result['ssim_distance'],
                result['feature_space_diversity'],
                result['mean_sharpness']
            ])
    
    print(f"Text embedding noise diversity results saved to {csv_file}")

if __name__ == "__main__":
    print("Running latent perturbation experiment...")
    run_unified_latent_experiment()
    
    print("Running codebook subset experiment...")
    run_codebook_subset_diversity_experiment()
    
    print("Running text embedding noise experiment...")
    run_text_embedding_noise_experiment()
    
    print("All experiments completed!")