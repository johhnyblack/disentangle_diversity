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
from sklearn.cluster import KMeans

from inference_VQ_Diffusion import VQ_Diffusion
from vq_analyzer import VQShrinkageAnalyzer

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
    
    # 直接使用CUDA设备
    image_tensor = image_tensor.cuda()
    image_tensor = image_tensor * 2.0 - 1.0  # 规范化到[-1, 1]
    
    with torch.no_grad():
        # 使用正确的路径访问content_codec
        tokens = model.model.content_codec.get_tokens(image_tensor * 127.5 + 127.5)  # 转回[0, 255]
        return tokens['token']

def run_vq_latent_perturbation_experiment():
    """VQ-Diffusion的latent扰动实验 - 使用与aMUSEd相同的连续latent噪声方法"""
    result_dir = "/home/users/nus/ophv119/scratch/VQ-Diffusion/vqdiff_results"
    os.makedirs(result_dir, exist_ok=True)
    
    print("Loading VQ-Diffusion model...")
    model = VQ_Diffusion(
        config='configs/ithq.yaml', 
        path='OUTPUT/pretrained_model/ithq_learnable.pth'
    )
    
    # 生成基础图像
    prompt = "a long exposure photo of waterfall"
    print(f"Generating base image with prompt: {prompt}")
    
    # 使用内存生成
    with torch.no_grad():
        data_i = {'text': [prompt], 'image': None}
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
    
    base_image.save(os.path.join(result_dir, "base_image.png"))
    
    # 获取基础图像的连续latent表示（VQ编码前）
    image_array = np.array(base_image).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    image_tensor = image_tensor.cuda() * 2.0 - 1.0
    
    with torch.no_grad():
        # 获取VQ编码前的连续latent
        encoded = model.model.content_codec.enc.encoder(image_tensor * 127.5 + 127.5)
        base_latents = model.model.content_codec.enc.quant_conv(encoded)
    
    # 扩展噪声扰动实验范围
    noise_scales = [0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
    
    all_distances = []
    output_distances = {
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
        
        if noise_scale == 0:
            perturbed_latents = base_latents.clone()
            input_distance = 0.0
        else:
            # 在连续latent空间添加高斯噪声
            perturbation_noise = torch.randn_like(base_latents.float()) * noise_scale
            perturbed_latents = base_latents + perturbation_noise.to(base_latents.dtype)
            input_distance = torch.norm(perturbation_noise).item()
        
        all_distances.append(input_distance)
        
        # 通过VQ量化后解码
        with torch.no_grad():
            quantized = model.model.content_codec.enc.quantize(perturbed_latents)['quantize']
            post_quant = model.model.content_codec.dec.post_quant_conv(quantized)
            variant_image_tensor = model.model.content_codec.dec.decoder(post_quant)
            variant_image_tensor = torch.clamp(variant_image_tensor, -1., 1.)
            variant_image_tensor = (variant_image_tensor + 1.) / 2. * 255
        
        variant_image_np = variant_image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        variant_image_np = np.clip(variant_image_np, 0, 255).astype(np.uint8)
        variant_image = Image.fromarray(variant_image_np)
        
        # 计算各种距离 - 不保存中间图片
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
        
        output_distances['lpips'].append(lpips_distance)
        output_distances['ssim'].append(ssim_distance)
        output_distances['pixel_cosine'].append(pixel_cosine_distance)
        output_distances['feature_cosine'].append(feature_cosine_distance)
        output_distances['mse'].append(mse_distance)
        
        # 只保存几个关键的变体图像 (noise_scale为0, 0.1, 0.5, 1.0的)
        if noise_scale in [0, 0.1, 0.5, 1.0]:
            variant_image.save(os.path.join(result_dir, f"variant_noise_{noise_scale}.png"))
    
    # 保存CSV结果
    csv_file = os.path.join(result_dir, "vq_latent_perturbation_results.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Noise Scale', 'Input Distance (Latent L2)', 'LPIPS', 'SSIM', 'Pixel Cosine', 'ResNet Feature', 'MSE'])
        
        for i, noise_scale in enumerate(noise_scales):
            writer.writerow([
                noise_scale,
                all_distances[i],
                output_distances['lpips'][i],
                output_distances['ssim'][i],
                output_distances['pixel_cosine'][i],
                output_distances['feature_cosine'][i],
                output_distances['mse'][i]
            ])
    
    print(f"Latent perturbation results saved to {csv_file}")

def run_vq_codebook_subset_experiment():
    """VQ-Diffusion的codebook子集实验 - 包括随机和聚类两种方法"""
    result_dir = "/home/users/nus/ophv119/scratch/VQ-Diffusion/vqdiff_results"
    os.makedirs(result_dir, exist_ok=True)
    
    print("Loading VQ-Diffusion model...")
    model = VQ_Diffusion(
        config='configs/ithq.yaml', 
        path='OUTPUT/pretrained_model/ithq_learnable.pth'
    )
    
    prompt = "a long exposure photo of waterfall"
    subset_ratios = [1.0, 0.75, 0.5, 0.25, 0.125]
    num_samples_per_subset = 20  # 减少样本数量
    
    # 生成参考图像 - 直接在内存中处理，不保存到文件
    print("Generating reference images for FID calculation...")
    reference_images = []
    
    with torch.no_grad():
        data_i = {'text': [prompt], 'image': None}
        model.model.guidance_scale = 1.0
        model_out = model.model.generate_content(
            batch=data_i,
            filter_ratio=0,
            replicate=20,  # 减少参考图片数量
            content_ratio=1,
            return_att_weight=False,
            sample_type="top0.86r",
        )
        content = model_out['content']
        content_np = content.permute(0, 2, 3, 1).to('cpu').numpy().astype(np.uint8)
        
        for i in range(content_np.shape[0]):
            ref_image = Image.fromarray(content_np[i])
            reference_images.append(ref_image)
    
    reference_quality = calculate_image_quality_metrics(reference_images)
    reference_features = reference_quality['inception_features']
    
    # 获取codebook
    content_codec = model.model.content_codec
    quantizer = content_codec.enc.quantize
    original_embedding = quantizer.embed_weight.clone()
    total_codes = original_embedding.shape[0]
    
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
    
    # 测试两种方法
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
                    subset_indices = torch.randperm(total_codes, device=original_embedding.device)[:subset_size]
                    restricted_embedding = original_embedding.clone()
                    mask = torch.ones(total_codes, dtype=torch.bool, device=original_embedding.device)
                    mask[subset_indices] = False
                    restricted_embedding[mask] = restricted_embedding[mask] + 1000.0
                    
                elif method == 'kmeans':
                    cluster_centers = kmeans_centers[subset_ratio]
                    cluster_centers_tensor = torch.from_numpy(cluster_centers).to(original_embedding.device, original_embedding.dtype)
                    distances = torch.cdist(cluster_centers_tensor, original_embedding)
                    closest_indices = torch.argmin(distances, dim=1)
                    restricted_embedding = original_embedding.clone()
                    mask = torch.ones(total_codes, dtype=torch.bool, device=original_embedding.device)
                    mask[closest_indices] = False
                    restricted_embedding[mask] = restricted_embedding[mask] + 1000.0
                
                quantizer.embed_weight.data = restricted_embedding
            
            # 在内存中生成样本，不保存到文件
            generated_images = []
            with torch.no_grad():
                data_i = {'text': [prompt], 'image': None}
                model.model.guidance_scale = 1.0
                model_out = model.model.generate_content(
                    batch=data_i,
                    filter_ratio=0,
                    replicate=num_samples_per_subset,
                    content_ratio=1,
                    return_att_weight=False,
                    sample_type="top0.86r",
                )
                content = model_out['content']
                content_np = content.permute(0, 2, 3, 1).to('cpu').numpy().astype(np.uint8)
                
                for i in range(content_np.shape[0]):
                    sample_image = Image.fromarray(content_np[i])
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
            
            # 只保存几张代表性图片 (第一张)
            if subset_ratio in [1.0, 0.5, 0.125] and len(generated_images) > 0:
                generated_images[0].save(os.path.join(result_dir, f"{method}_subset_{subset_ratio}_sample.png"))
            
            # 恢复原始embedding
            quantizer.embed_weight.data = original_embedding
        
        all_results[method] = results
    
    # 保存两种方法的CSV结果
    for method, results in all_results.items():
        csv_file = os.path.join(result_dir, f"vq_codebook_subset_{method}_results.csv")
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
    comparison_csv = os.path.join(result_dir, "vq_codebook_subset_comparison.csv")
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
    
    print(f"Codebook subset results saved to {result_dir}")

def run_vq_codebook_analysis():
    """分析VQ-Diffusion的codebook使用情况 - 简化版本，不保存临时文件"""
    result_dir = "/home/users/nus/ophv119/scratch/VQ-Diffusion/vqdiff_results"
    os.makedirs(result_dir, exist_ok=True)
    
    print("Loading VQ-Diffusion model...")
    model = VQ_Diffusion(
        config='configs/ithq.yaml', 
        path='OUTPUT/pretrained_model/ithq_learnable.pth'
    )
    
    content_codec = model.model.content_codec
    analyzer = VQShrinkageAnalyzer(content_codec, device='cuda')
    
    # 减少测试的prompt数量
    prompts = [
        "a long exposure photo of waterfall",
        "a red car on the street", 
        "a cat sitting on a chair"
    ]
    
    print("Generating samples for codebook analysis...")
    for i, prompt in enumerate(prompts):
        print(f"Generating samples for prompt {i+1}: {prompt}")
        
        # 直接在内存中生成和分析，不保存临时文件
        with torch.no_grad():
            data_i = {'text': [prompt], 'image': None}
            model.model.guidance_scale = 1.0
            model_out = model.model.generate_content(
                batch=data_i,
                filter_ratio=0,
                replicate=5,  # 减少每个prompt的样本数量
                content_ratio=1,
                return_att_weight=False,
                sample_type="top0.86r",
            )
            content = model_out['content']
            content_np = content.permute(0, 2, 3, 1).to('cpu').numpy().astype(np.uint8)
            
            for j in range(content_np.shape[0]):
                sample_image = Image.fromarray(content_np[j])
                
                # 获取token并添加到分析器
                tokens = get_vqvae_latents(model, sample_image)
                analyzer.add_used_tokens(tokens)
                
                # 添加解码器多样性样本
                token_sequence_id = f"prompt_{i}_sample_{j}"
                analyzer.add_decoder_diversity_sample(token_sequence_id, sample_image)
    
    # 运行分析
    print("Running codebook analysis...")
    analysis_results = analyzer.run_analysis_and_save(result_dir)
    
    print(f"Codebook analysis completed. Results saved to {result_dir}")
    print(f"Used {analysis_results['used_codes']}/{analysis_results['codebook_size']} codes ({analysis_results['usage_ratio']:.1%})")
    print(f"Shrinkage detected: {analysis_results['shrinkage_detected']}")
    print(f"Shrinkage score: {analysis_results['shrinkage_score']:.3f}")

if __name__ == "__main__":
    print("Running VQ-Diffusion codebook analysis...")
    run_vq_codebook_analysis()
    
    print("\nRunning VQ-Diffusion latent perturbation experiment...")
    run_vq_latent_perturbation_experiment()
    
    print("\nRunning VQ-Diffusion codebook subset experiment...")
    run_vq_codebook_subset_experiment()
    
    print("\nAll VQ-Diffusion experiments completed!")
    print("Running VQ-Diffusion codebook analysis...")
    run_vq_codebook_analysis()
    
    print("\nRunning VQ-Diffusion latent perturbation experiment...")
    run_vq_latent_perturbation_experiment()
    
    print("\nRunning VQ-Diffusion codebook subset experiment...")
    run_vq_codebook_subset_experiment()
    
    print("\nAll VQ-Diffusion experiments completed!")
