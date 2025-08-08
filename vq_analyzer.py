import torch
import numpy as np
from torch.nn import functional as F
import logging
from PIL import Image

logger = logging.getLogger(__name__)

class VQShrinkageAnalyzer:
    def __init__(self, vqvae_model, device='cuda'):
        self.vqvae = vqvae_model
        self.device = device
        
        # 直接获取codebook - PatchVQVAE结构
        if hasattr(self.vqvae, 'enc') and hasattr(self.vqvae.enc, 'quantize'):
            self.codebook = self.vqvae.enc.quantize.embed_weight
        else:
            # 查找所有模块中的embed_weight
            for name, module in self.vqvae.named_modules():
                if hasattr(module, 'embed_weight'):
                    self.codebook = module.embed_weight
                    break
            else:
                raise AttributeError(f"Cannot find embed_weight in {type(self.vqvae)}")
        
        self.num_codes = self.codebook.shape[0]
        self.code_dim = self.codebook.shape[1]
        
        # 存储使用的code indices
        self.used_codes = []
        
        # 存储每个prompt的图像特征用于多样性计算
        self.prompt_features = {}  # {prompt_idx: [features_list]}
        
        # 存储解码器多样性实验数据
        self.decoder_diversity_data = {}  # {token_sequence_id: [images_list]}
        
        print(f"VQ Codebook: {self.num_codes} codes × {self.code_dim} dimensions")
    
    def add_used_tokens(self, token_indices):
        """添加使用的token indices"""
        if torch.is_tensor(token_indices):
            self.used_codes.append(token_indices.detach().cpu())
    
    def add_image_features(self, prompt_idx, latent_codes):
        """添加图像的latent特征用于多样性计算"""
        if prompt_idx not in self.prompt_features:
            self.prompt_features[prompt_idx] = []
        
        # 将latent codes转换为特征向量 (flatten)
        if torch.is_tensor(latent_codes):
            features = latent_codes.detach().cpu().flatten().numpy()
        else:
            features = latent_codes.flatten()
        
        self.prompt_features[prompt_idx].append(features)
    
    def add_decoder_diversity_sample(self, token_sequence_id, image):
        """添加解码器多样性实验的图像样本"""
        if token_sequence_id not in self.decoder_diversity_data:
            self.decoder_diversity_data[token_sequence_id] = []
        
        # 将PIL图像转换为特征向量 (flatten pixels)
        if isinstance(image, Image.Image):
            # 直接使用像素值作为特征，调整大小以减少计算量
            image_resized = image.resize((64, 64))  # 减小尺寸以提高计算效率
            image_array = np.array(image_resized).flatten()  # 展平为一维向量
        else:
            # 如果是tensor，转换为numpy array并展平
            if torch.is_tensor(image):
                image_array = image.detach().cpu().numpy().flatten()
            else:
                image_array = image.flatten()
        
        self.decoder_diversity_data[token_sequence_id].append(image_array)

    def analyze_codebook_usage(self):
        """分析codebook使用情况"""
        if not self.used_codes:
            return {
                'total_codes': self.num_codes,
                'used_codes': 0,
                'usage_ratio': 0.0,
                'usage_entropy': 0.0,
                'total_tokens_used': 0,
                'used_code_indices': np.array([]),
            }
        
        # 合并所有使用的codes
        all_used_codes = torch.cat([codes.flatten() for codes in self.used_codes])
        
        # 过滤有效的token indices
        mask_token_id = 8192
        valid_codes = all_used_codes[all_used_codes < self.num_codes]
        valid_codes = valid_codes[valid_codes != mask_token_id]
        
        if len(valid_codes) == 0:
            return {
                'total_codes': self.num_codes,
                'used_codes': 0,
                'usage_ratio': 0.0,
                'usage_entropy': 0.0,
                'total_tokens_used': 0,
                'used_code_indices': np.array([]),
            }
        
        unique_codes, counts = torch.unique(valid_codes, return_counts=True)
        
        # 计算使用频率熵
        probs = counts.float() / counts.sum()
        entropy = -torch.sum(probs * torch.log2(probs + 1e-8)).item()
        
        return {
            'total_codes': self.num_codes,
            'used_codes': len(unique_codes),
            'usage_ratio': len(unique_codes) / self.num_codes,
            'usage_entropy': entropy,
            'total_tokens_used': len(valid_codes),
            'used_code_indices': unique_codes.numpy(),
        }
    
    def detect_shrinkage(self, usage):
        """检测shrinkage"""
        indicators = {
            'low_usage_diversity': usage['usage_ratio'] < 0.5,
            'low_usage_entropy': usage['usage_entropy'] < 3.0,
        }
        
        shrinkage_score = sum(indicators.values()) / len(indicators)
        
        return {
            'shrinkage_detected': shrinkage_score >= 0.5,
            'shrinkage_score': shrinkage_score,
            'indicators': indicators,
        }
    
    def calculate_decoder_diversity_metrics(self):
        """计算解码器多样性指标"""
        sequence_vendi_scores = []
        sequence_cosine_distances = []
        
        for seq_id, features_list in self.decoder_diversity_data.items():
            if len(features_list) < 2:
                continue
                
            features_matrix = np.array(features_list)  # [n_images, feature_dim]
            
            # 计算相似度矩阵(使用cosine相似度)
            from sklearn.metrics.pairwise import cosine_similarity
            similarity_matrix = cosine_similarity(features_matrix)
            
            # 计算Vendi score
            eigenvals = np.linalg.eigvals(similarity_matrix)
            eigenvals = eigenvals[eigenvals > 1e-8]  # 过滤接近0的特征值
            eigenvals = eigenvals / np.sum(eigenvals)  # 归一化
            
            # 计算熵
            entropy = -np.sum(eigenvals * np.log(eigenvals + 1e-8))
            vendi_score = np.exp(entropy)
            sequence_vendi_scores.append(vendi_score)
            
            # 计算cosine距离
            n = len(features_list)
            triu_indices = np.triu_indices(n, k=1)
            similarities = similarity_matrix[triu_indices]
            distances = 1 - similarities
            mean_distance = np.mean(distances)
            sequence_cosine_distances.append(mean_distance)
        
        return {
            'decoder_diversity': {
                'num_token_sequences': len(self.decoder_diversity_data),
                'total_images_per_sequence': len(list(self.decoder_diversity_data.values())[0]) if self.decoder_diversity_data else 0,
                'vendi': {
                    'mean_decoder_vendi': np.mean(sequence_vendi_scores) if sequence_vendi_scores else 0.0,
                    'std_decoder_vendi': np.std(sequence_vendi_scores) if sequence_vendi_scores else 0.0
                },
                'cosine': {
                    'mean_decoder_cosine_distance': np.mean(sequence_cosine_distances) if sequence_cosine_distances else 0.0,
                    'std_decoder_cosine_distance': np.std(sequence_cosine_distances) if sequence_cosine_distances else 0.0
                }
            }
        }
    
    def run_analysis_and_save(self, output_dir):
        """运行完整分析并保存结果"""
        # 分析
        usage_stats = self.analyze_codebook_usage()
        shrinkage_stats = self.detect_shrinkage(usage_stats)
        
        # 计算解码器多样性指标
        logger.info("Calculating decoder diversity metrics...")
        decoder_diversity_stats = self.calculate_decoder_diversity_metrics()
        
        # 简化的文本报告
        with open(f"{output_dir}/vq_analysis_report.txt", 'w') as f:
            f.write("VQ CODEBOOK ANALYSIS REPORT\n")
            f.write("="*40 + "\n\n")
            
            f.write(f"Codebook: {self.num_codes} codes × {self.code_dim} dimensions\n")
            f.write(f"Usage: {usage_stats['used_codes']}/{usage_stats['total_codes']} ({usage_stats['usage_ratio']:.1%})\n")
            
            # 添加解码器多样性结果
            if decoder_diversity_stats['decoder_diversity']['num_token_sequences'] > 0:
                f.write(f"DECODER DIVERSITY ANALYSIS:\n")
                f.write(f"Token sequences tested: {decoder_diversity_stats['decoder_diversity']['num_token_sequences']}\n")
                f.write(f"Images per sequence: {decoder_diversity_stats['decoder_diversity']['total_images_per_sequence']}\n")
                f.write(f"Mean Decoder Vendi Score: {decoder_diversity_stats['decoder_diversity']['vendi']['mean_decoder_vendi']:.4f} ± {decoder_diversity_stats['decoder_diversity']['vendi']['std_decoder_vendi']:.4f}\n")
                f.write(f"Mean Decoder Cosine Distance: {decoder_diversity_stats['decoder_diversity']['cosine']['mean_decoder_cosine_distance']:.4f} ± {decoder_diversity_stats['decoder_diversity']['cosine']['std_decoder_cosine_distance']:.4f}\n\n")
            
            f.write(f"Shrinkage Detected: {'YES' if shrinkage_stats['shrinkage_detected'] else 'NO'}\n")
            f.write(f"Shrinkage Score: {shrinkage_stats['shrinkage_score']:.2f}\n")
        
        # 返回完整结果
        result = {
            'codebook_size': self.num_codes,
            'code_dimension': self.code_dim,
            'used_codes': usage_stats['used_codes'],
            'usage_ratio': usage_stats['usage_ratio'],
            'usage_entropy': usage_stats['usage_entropy'],
            'total_tokens_used': usage_stats['total_tokens_used'],
            'shrinkage_detected': shrinkage_stats['shrinkage_detected'],
            'shrinkage_score': shrinkage_stats['shrinkage_score'],
            'indicators': shrinkage_stats['indicators'],
            'decoder_diversity': decoder_diversity_stats['decoder_diversity'],
        }
        
        return result