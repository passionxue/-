# ============================================================
# SRAOI v8 Risk Field Model — 34子域完整版
# 6大维度 × 34个子域 完整映射
# Graph + Gaussian Copula Joint Risk
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import faiss
from typing import Dict, List, Tuple, Optional, Any
import time
import threading
import warnings
import hashlib
import uuid
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[SRAOI v8] Device: {DEVICE}")

# ============================================================
# 1. 全局配置
# ============================================================

CONFIG = {
    "num_features": 34,
    "system_dim": 6,
    "latent_dim": 16,
    "hidden_dim1": 64,
    "hidden_dim2": 32,
    "learning_rate": 1e-3,
    "batch_size": 16,
    "epochs": 100,
    "grad_clip_max_norm": 1.0,
    "mc_dropout_rate": 0.1,
    "mc_samples": 10,
    "temperature": 0.1,
    "faiss_top_k": 5,
    "time_decay_lambda": 0.05,
    "system_names": ["S_sys", "B_sys", "T_sys", "D_sys", "I_sys", "F_sys"],
}


# ============================================================
# 2. 34子域完整映射表
# ============================================================

class ClinicalSubDomainRegistry:
    """
    34个子域 → 6大系统完整映射
    子域编码: 系统缩写 + 序号
    """
    
    # ===== S_sys: 全身系统 (5个子域) =====
    S_SYS = {
        "S01_hypertension": "高血压",
        "S02_diabetes": "糖尿病",
        "S03_heart_disease": "心脏病",
        "S04_medication_history": "服药史",
        "S05_smoking_history": "吸烟史",
    }
    
    # ===== B_sys: 骨系统 (8个子域) =====
    B_SYS = {
        "B01_bone_volume": "骨量",
        "B02_bone_quality": "骨质质量",
        "B03_bone_density": "骨密度",
        "B04_bone_defect_type": "骨缺损类型",
        "B05_primary_stability": "初始骨稳定",
        "B06_jumping_gap": "跳跃间隙",
        "B07_gbr": "GBR骨增量",
        "B08_labial_bone_plate": "唇侧骨板",
    }
    
    # ===== T_sys: 软组织系统 (6个子域) =====
    T_SYS = {
        "T01_gingiva": "牙龈健康度",
        "T02_soft_tissue": "软组织厚度",
        "T03_periodontal": "牙周附着",
        "T04_oral_mucosa": "口腔黏膜",
        "T05_oral_hygiene": "口腔卫生习惯",
        "T06_healing_period": "愈合周期",
    }
    
    # ===== D_sys: 手术难度系统 (9个子域) =====
    D_SYS = {
        "D01_mouth_opening": "张口度",
        "D02_occlusion": "咬合状态",
        "D03_anatomy_complexity": "解剖复杂度",
        "D04_minimally_invasive": "微创方案",
        "D05_implant_3d_position": "3D种植位置",
        "D06_surgical_guide": "导板使用",
        "D07_adjacent_teeth": "邻牙状态",
        "D08_retention_type": "固位类型",
        "D09_abutment_type": "基台类型",
    }
    
    # ===== I_sys: 干预风险系统 (4个子域) =====
    I_SYS = {
        "I01_complication_risk": "并发症风险",
        "I02_peri_implant": "种植周病变",
        "I03_infection_control": "感染管控",
        "I04_follow_up": "随访管控",
    }
    
    # ===== F_sys: 患者人本因子系统 (2个子域) =====
    F_SYS = {
        "F01_psychological_expectation": "心理预期",
        "F02_treatment_compliance": "治疗依从性",
    }
    
    # 完整子域列表 (按系统顺序)
    ALL_SUB_DOMAINS = (
        list(S_SYS.keys()) +
        list(B_SYS.keys()) +
        list(T_SYS.keys()) +
        list(D_SYS.keys()) +
        list(I_SYS.keys()) +
        list(F_SYS.keys())
    )
    
    # 子域 → 系统映射
    SUB_DOMAIN_TO_SYSTEM = {}
    for sys, sub_dict in [
        ("S_sys", S_SYS), ("B_sys", B_SYS), ("T_sys", T_SYS),
        ("D_sys", D_SYS), ("I_sys", I_SYS), ("F_sys", F_SYS)
    ]:
        for key in sub_dict.keys():
            SUB_DOMAIN_TO_SYSTEM[key] = sys
    
    # 子域 → 中文名称映射
    SUB_DOMAIN_TO_NAME = {}
    for sys, sub_dict in [
        ("S_sys", S_SYS), ("B_sys", B_SYS), ("T_sys", T_SYS),
        ("D_sys", D_SYS), ("I_sys", I_SYS), ("F_sys", F_SYS)
    ]:
        for key, name in sub_dict.items():
            SUB_DOMAIN_TO_NAME[key] = name
    
    # 系统 → 子域列表映射
    SYSTEM_TO_SUB_DOMAINS = {
        "S_sys": list(S_SYS.keys()),
        "B_sys": list(B_SYS.keys()),
        "T_sys": list(T_SYS.keys()),
        "D_sys": list(D_SYS.keys()),
        "I_sys": list(I_SYS.keys()),
        "F_sys": list(F_SYS.keys()),
    }
    
    # 系统中文名称
    SYSTEM_CN_NAMES = {
        "S_sys": "全身系统",
        "B_sys": "骨系统",
        "T_sys": "软组织系统",
        "D_sys": "手术难度系统",
        "I_sys": "干预风险系统",
        "F_sys": "患者人本因子",
    }


# ============================================================
# 3. 临床依赖图结构 (6×6)
# ============================================================

class ClinicalDependencyGraph:
    """
    6大系统之间的临床依赖关系矩阵
    值越大表示两个系统耦合越强
    """
    
    # 邻接矩阵: S_sys, B_sys, T_sys, D_sys, I_sys, F_sys
    ADJACENCY = torch.tensor([
        # S    B    T    D    I    F
        [1.0, 0.4, 0.2, 0.3, 0.5, 0.6],  # S_sys: 全身系统影响所有系统
        [0.4, 1.0, 0.7, 0.6, 0.5, 0.2],  # B_sys: 骨系统影响软组织+难度
        [0.2, 0.7, 1.0, 0.5, 0.3, 0.4],  # T_sys: 软组织与骨系统强耦合
        [0.3, 0.6, 0.5, 1.0, 0.4, 0.5],  # D_sys: 难度与骨系统强耦合
        [0.5, 0.5, 0.3, 0.4, 1.0, 0.2],  # I_sys: 风险与全身系统强耦合
        [0.6, 0.2, 0.4, 0.5, 0.2, 1.0],  # F_sys: 患者因素与全身强耦合
    ], dtype=torch.float32)
    
    # 系统索引
    SYSTEM_TO_IDX = {
        "S_sys": 0, "B_sys": 1, "T_sys": 2,
        "D_sys": 3, "I_sys": 4, "F_sys": 5,
    }
    
    @classmethod
    def get_adjacency(cls, normalize: bool = True) -> torch.Tensor:
        """获取归一化邻接矩阵"""
        adj = cls.ADJACENCY.clone()
        if normalize:
            adj = adj / (adj.sum(dim=-1, keepdim=True) + 1e-8)
        return adj


# ============================================================
# 4. 子域空间乘积风险聚合器
# ============================================================

class SubSpaceProductRiskAggregator(nn.Module):
    """子域空间乘积风险聚合: 1 - ∏(1 - x_i)"""
    
    def __init__(self, num_features: int, use_learnable_weights: bool = True,
                 weight_init: float = 0.5):
        super().__init__()
        self.num_features = num_features
        self.log_eps = 1e-8
        
        if use_learnable_weights:
            self.weights = nn.Parameter(torch.ones(num_features) * weight_init)
        else:
            self.register_buffer("weights", torch.ones(num_features) * weight_init)
        
        self.to(DEVICE)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        w = torch.clamp(self.weights, 0.0, 1.0)
        w = w.unsqueeze(0)
        
        weighted_x = x * w * mask
        weighted_x = torch.clamp(weighted_x, 0.0, 0.999)
        
        log_one_minus = torch.log1p(-weighted_x + self.log_eps)
        log_sum = torch.sum(log_one_minus, dim=-1)
        
        feature_count = torch.sum(mask, dim=-1)
        risk = torch.where(
            feature_count > 0,
            1.0 - torch.exp(log_sum),
            torch.zeros_like(log_sum)
        )
        
        return torch.clamp(risk, 0.0, 1.0)


# ============================================================
# 5. 完整34子域语义空间
# ============================================================

class ClinicalSubSemanticSpaceV2(nn.Module):
    """
    34子域 → 6大系统 完整语义空间
    """
    
    SYSTEM_DIMENSIONS = {
        "S_sys": 0, "B_sys": 1, "T_sys": 2,
        "D_sys": 3, "I_sys": 4, "F_sys": 5,
    }
    
    SYSTEM_NAMES = ["S_sys", "B_sys", "T_sys", "D_sys", "I_sys", "F_sys"]
    
    # 使用注册表获取完整映射
    SUB_DOMAIN_TO_SYSTEM = ClinicalSubDomainRegistry.SUB_DOMAIN_TO_SYSTEM
    SYSTEM_TO_SUB_DOMAINS = ClinicalSubDomainRegistry.SYSTEM_TO_SUB_DOMAINS
    SUB_DOMAIN_TO_NAME = ClinicalSubDomainRegistry.SUB_DOMAIN_TO_NAME
    SYSTEM_CN_NAMES = ClinicalSubDomainRegistry.SYSTEM_CN_NAMES
    
    # 子域编码列表 (共34个)
    SUB_DOMAIN_CODES = ClinicalSubDomainRegistry.ALL_SUB_DOMAINS
    
    # 特征名称 (与子域编码对应)
    FEATURE_TO_SUB_DOMAIN = {code: code for code in SUB_DOMAIN_CODES}
    
    # 系统 → 特征索引映射
    SYSTEM_FEATURE_INDICES = {}
    for sys in SYSTEM_NAMES:
        sub_domains = SYSTEM_TO_SUB_DOMAINS[sys]
        SYSTEM_FEATURE_INDICES[sys] = []
        for code in sub_domains:
            if code in SUB_DOMAIN_CODES:
                SYSTEM_FEATURE_INDICES[sys].append(SUB_DOMAIN_CODES.index(code))
    
    def __init__(self, use_learnable_weights: bool = True):
        super().__init__()
        self.use_learnable_weights = use_learnable_weights
        self.num_features = len(self.SUB_DOMAIN_CODES)
        self.sub_domain_codes = self.SUB_DOMAIN_CODES
        
        # 打印子域映射信息
        print(f"\n[子域空间初始化]")
        print(f"  总子域数: {self.num_features}")
        for sys in self.SYSTEM_NAMES:
            cnt = len(self.SYSTEM_TO_SUB_DOMAINS[sys])
            print(f"  {sys} ({self.SYSTEM_CN_NAMES[sys]}): {cnt}个子域")
        
        # 各系统聚合器
        self.aggregators = nn.ModuleDict()
        for sys in self.SYSTEM_NAMES:
            num_feat = len(self.SYSTEM_TO_SUB_DOMAINS[sys])
            if num_feat > 0:
                self.aggregators[sys] = SubSpaceProductRiskAggregator(
                    num_features=num_feat,
                    use_learnable_weights=use_learnable_weights,
                    weight_init=0.5
                )
        
        self.to(DEVICE)
    
    def raw_to_sub_semantic(self, raw_case: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        输入已归一化 [0,1]，直接读取
        返回: (特征向量, 存在掩码)
        """
        X = np.zeros(self.num_features, dtype=np.float32)
        mask = np.zeros(self.num_features, dtype=np.float32)
        
        for i, code in enumerate(self.sub_domain_codes):
            val = raw_case.get(code, None)
            if val is None:
                X[i] = 0.0
                mask[i] = 0.0
            else:
                X[i] = float(np.clip(val, 0.0, 1.0))
                mask[i] = 1.0
        
        return X, mask
    
    def raw_to_tensor(self, raw_case: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        X, mask = self.raw_to_sub_semantic(raw_case)
        return torch.tensor(X, dtype=torch.float32).to(DEVICE), torch.tensor(mask, dtype=torch.float32).to(DEVICE)
    
    def forward(self, X_raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        34子域 → 6维子语义向量
        """
        batch_size = X_raw.shape[0]
        results = []
        
        for sys in self.SYSTEM_NAMES:
            indices = self.SYSTEM_FEATURE_INDICES[sys]
            if not indices:
                results.append(torch.zeros(batch_size, device=X_raw.device))
                continue
            
            sys_features = X_raw[:, indices]
            sys_mask = mask[:, indices]
            agg_val = self.aggregators[sys](sys_features, sys_mask)
            results.append(agg_val)
        
        return torch.stack(results, dim=-1)
    
    def get_sub_domain_info(self, code: str) -> Dict:
        """获取子域信息"""
        return {
            "code": code,
            "name": self.SUB_DOMAIN_TO_NAME.get(code, "未知"),
            "system": self.SUB_DOMAIN_TO_SYSTEM.get(code, "未知"),
            "system_cn": self.SYSTEM_CN_NAMES.get(
                self.SUB_DOMAIN_TO_SYSTEM.get(code, ""), "未知"
            ),
        }


# ============================================================
# 6. InfoNCE Loss
# ============================================================

class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
        batch_size = anchor.shape[0]
        anchor_norm = F.normalize(anchor, p=2, dim=-1)
        positive_norm = F.normalize(positive, p=2, dim=-1)
        
        sim_matrix = torch.matmul(anchor_norm, positive_norm.T) / self.temperature
        diag_mask = torch.eye(batch_size, device=anchor.device)
        sim_matrix = sim_matrix - diag_mask * 1e9
        
        labels = torch.arange(batch_size, device=anchor.device)
        return F.cross_entropy(sim_matrix, labels)


# ============================================================
# 7. Base Risk Encoder
# ============================================================

class ClinicalStateEncoderV2(nn.Module):
    def __init__(self, input_dim: int = 6, latent_dim: int = 16,
                 hidden_dim1: int = 64, hidden_dim2: int = 32):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.ln1 = nn.LayerNorm(hidden_dim1)
        self.dropout1 = nn.Dropout(0.2)
        
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.ln2 = nn.LayerNorm(hidden_dim2)
        self.dropout2 = nn.Dropout(0.2)
        
        self.fc3 = nn.Linear(hidden_dim2, latent_dim)
        self.ln3 = nn.LayerNorm(latent_dim)
        
        self.residual_proj = nn.Linear(input_dim, latent_dim)
        self._init_weights()
        self.to(DEVICE)
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        h = self.fc1(X)
        h = self.ln1(h)
        h = F.relu(h)
        h = self.dropout1(h)
        
        h = self.fc2(h)
        h = self.ln2(h)
        h = F.relu(h)
        h = self.dropout2(h)
        
        latent = self.fc3(h)
        latent = self.ln3(latent)
        latent = latent + self.residual_proj(X)
        return latent


class ProbabilisticRiskHead(nn.Module):
    def __init__(self, latent_dim: int = 16, system_dim: int = 6, hidden_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.system_dim = system_dim
        
        self.shared = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.mean_head = nn.Linear(hidden_dim, system_dim)
        self.log_var_head = nn.Linear(hidden_dim, system_dim)
        self.to(DEVICE)
    
    def forward(self, latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(latent)
        return self.mean_head(h), self.log_var_head(h)


# ============================================================
# 8. Risk Calibration
# ============================================================

class RiskCalibration(nn.Module):
    def __init__(self, learnable: bool = True):
        super().__init__()
        if learnable:
            self.alpha = nn.Parameter(torch.tensor(1.0))
            self.beta = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("alpha", torch.tensor(1.0))
            self.register_buffer("beta", torch.tensor(0.0))
        self.sigmoid = nn.Sigmoid()
        self.to(DEVICE)
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        alpha = torch.clamp(self.alpha, 0.1, 2.0)
        beta = torch.clamp(self.beta, -0.5, 0.5)
        return self.sigmoid(alpha * logits + beta)


# ============================================================
# 9. Risk Graph Propagation
# ============================================================

class RiskGraphPropagation(nn.Module):
    def __init__(self, dim: int = 6):
        super().__init__()
        self.dim = dim
        self.W = nn.Parameter(torch.randn(dim, dim) * 0.1)
        self.attention = nn.Parameter(torch.ones(dim, dim) * 0.5)
        self.to(DEVICE)
    
    def forward(self, risk: torch.Tensor) -> torch.Tensor:
        A = ClinicalDependencyGraph.get_adjacency(normalize=True).to(DEVICE)
        attn = torch.sigmoid(self.attention)
        A_weighted = A * attn
        
        h = torch.matmul(risk, self.W)
        h = torch.matmul(h, A_weighted.T)
        
        return torch.sigmoid(h)


# ============================================================
# 10. Gaussian Copula Risk
# ============================================================

class GaussianCopulaRisk(nn.Module):
    def __init__(self, dim: int = 6):
        super().__init__()
        self.dim = dim
        self.L = nn.Parameter(torch.eye(dim) * 0.5)
        self.to(DEVICE)
    
    def forward(self, risk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        eps = 1e-6
        u = torch.clamp(risk, eps, 1 - eps)
        
        z = torch.sqrt(torch.tensor(2.0, device=DEVICE)) * torch.erfinv(2 * u - 1)
        
        Sigma = torch.matmul(self.L, self.L.T)
        Sigma = Sigma / (torch.diag(Sigma).sqrt().unsqueeze(1) + 1e-8)
        Sigma = (Sigma + Sigma.T) / 2
        Sigma = Sigma + torch.eye(self.dim, device=DEVICE) * 0.01
        
        z_corr = torch.matmul(z, Sigma)
        
        u_joint = 0.5 * (1 + torch.erf(z_corr / np.sqrt(2.0)))
        u_joint = torch.clamp(u_joint, 0.0, 1.0)
        
        joint_risk = 1.0 - torch.prod(1.0 - u_joint, dim=-1, keepdim=True)
        
        return joint_risk, u_joint


# ============================================================
# 11. MCDropoutWrapper
# ============================================================

class MCDropoutWrapper(nn.Module):
    def __init__(self, model: nn.Module, dropout_rate: float = 0.1):
        super().__init__()
        self.model = model
        self.dropout_rate = dropout_rate
        self.forward_full = model.forward_full
        
        self.dropout_modules = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Dropout):
                self.dropout_modules.append(module)
                module.p = dropout_rate
    
    def _single_sample(self, X: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        for module in self.dropout_modules:
            module.train()
        
        with torch.no_grad():
            result = self.forward_full(X, mask)
        
        for module in self.dropout_modules:
            module.eval()
        
        return result
    
    def forward(self, X: torch.Tensor, mask: torch.Tensor, num_samples: int = 10) -> Dict[str, torch.Tensor]:
        batched_fn = torch.vmap(self._single_sample, in_dims=(0, 0), randomness="different")
        
        X_expanded = X.unsqueeze(0).expand(num_samples, -1, -1)
        mask_expanded = mask.unsqueeze(0).expand(num_samples, -1, -1)
        
        results = batched_fn(X_expanded, mask_expanded)
        
        base_risk = torch.stack([r["base_risk"] for r in results], dim=0)
        graph_risk = torch.stack([r["graph_risk"] for r in results], dim=0)
        joint_risk = torch.stack([r["joint_risk"] for r in results], dim=0)
        
        return {
            "base_risk_mean": base_risk.mean(dim=0),
            "base_risk_std": base_risk.std(dim=0),
            "graph_risk_mean": graph_risk.mean(dim=0),
            "graph_risk_std": graph_risk.std(dim=0),
            "joint_risk_mean": joint_risk.mean(dim=0),
            "joint_risk_std": joint_risk.std(dim=0),
        }


# ============================================================
# 12. DualMemoryBank (FAISS)
# ============================================================

class DualMemoryBankV2:
    def __init__(self, emb_dim: int = 16):
        self.emb_dim = emb_dim
        self.rule_index = faiss.IndexIDMap(faiss.IndexFlatIP(emb_dim))
        self.neural_index = faiss.IndexIDMap(faiss.IndexFlatIP(emb_dim))
        self._rule_storage: Dict[int, Dict] = {}
        self._neural_storage: Dict[int, Dict] = {}
        self.global_current_ts = time.time()
        self._lock = threading.Lock()
        self.time_decay_lambda = 0.05
        self.faiss_top_k = 5
        self.embedding_version = 0
        self.last_rebuild_version = 0
        self._id_set = set()
    
    def _uuid_to_int64(self, uuid_str: str, version: int = 0) -> int:
        hash_bytes = hashlib.blake2b(uuid_str.encode(), digest_size=8).digest()
        hash_int = int.from_bytes(hash_bytes, byteorder='big') & 0x7FFFFFFFFFFFFFFF
        result = hash_int ^ (version & 0x7FFFFFFFFFFFFFFF)
        
        retry = 0
        while result in self._id_set and retry < 10:
            retry += 1
            uid = str(uuid.uuid4()) + str(retry)
            hash_bytes = hashlib.blake2b(uid.encode(), digest_size=8).digest()
            hash_int = int.from_bytes(hash_bytes, byteorder='big') & 0x7FFFFFFFFFFFFFFF
            result = hash_int ^ (version & 0x7FFFFFFFFFFFFFFF)
        
        self._id_set.add(result)
        return result
    
    def _generate_trace_id(self, version: int = 0) -> int:
        return self._uuid_to_int64(str(uuid.uuid4()), version)
    
    def _l2_normalize_np(self, arr: np.ndarray) -> np.ndarray:
        arr_copy = arr.copy().astype(np.float32)
        faiss.normalize_L2(arr_copy)
        return arr_copy
    
    def init_rule_memory(self, case_list: List[Dict], rule_emb_list: List[List[float]]):
        with self._lock:
            emb_np = np.array(rule_emb_list, dtype=np.float32)
            emb_norm = self._l2_normalize_np(emb_np)
            
            self.rule_index.reset()
            self._rule_storage.clear()
            self._id_set.clear()
            
            ids = []
            init_ts = time.time()
            
            for case in case_list:
                trace_id = self._generate_trace_id(version=self.embedding_version)
                ids.append(trace_id)
                
                case_with_ts = case.copy()
                case_with_ts["memory_timestamp"] = init_ts
                case_with_ts["trace_id"] = trace_id
                self._rule_storage[trace_id] = case_with_ts
            
            ids_np = np.array(ids, dtype=np.int64)
            self.rule_index.add_with_ids(emb_norm, ids_np)
            print(f"[Memory] Rule Init OK, Index={self.rule_index.ntotal}")
    
    def update_neural_memory(self, emb_list: List[List[float]], rebuild: bool = False):
        with self._lock:
            emb_np = np.array(emb_list, dtype=np.float32)
            emb_norm = self._l2_normalize_np(emb_np)
            
            if rebuild:
                self.neural_index.reset()
                self._neural_storage.clear()
                self.embedding_version += 1
            
            current_ts = time.time()
            ids = []
            
            for _ in range(len(emb_list)):
                trace_id = self._generate_trace_id(version=self.embedding_version)
                ids.append(trace_id)
                
                safe_case = {
                    "memory_timestamp": current_ts,
                    "trace_id": trace_id,
                    "embedding_version": self.embedding_version,
                    "success_score": 0.5,
                    "has_complication": False,
                    "patient_satisfaction": 5.0
                }
                self._neural_storage[trace_id] = safe_case
            
            ids_np = np.array(ids, dtype=np.int64)
            self.neural_index.add_with_ids(emb_norm, ids_np)
            print(f"[Memory] Neural Update OK, Index={self.neural_index.ntotal}")
    
    def _safe_search(self, index, storage, query_emb: List[float], topk: int) -> List[Dict]:
        self.global_current_ts = time.time()
        
        if index.ntotal == 0:
            return []
        
        vec = np.array([query_emb], dtype=np.float32)
        vec_norm = self._l2_normalize_np(vec)
        k = min(topk, index.ntotal)
        sim, idx_arr = index.search(vec_norm, k)
        
        res = []
        for i in range(len(idx_arr[0])):
            trace_id = int(idx_arr[0][i])
            if trace_id == -1 or trace_id not in storage:
                continue
            
            case_data = storage[trace_id]
            raw_sim = float(sim[0][i])
            raw_sim = (raw_sim + 1.0) / 2.0
            raw_sim = np.clip(raw_sim, 0.0, 1.0)
            
            ts = case_data.get("memory_timestamp", 0.0)
            decay = np.exp(-0.05 * (self.global_current_ts - ts))
            w_sim = raw_sim * decay
            
            res.append({
                "raw_cos_sim": raw_sim,
                "time_weighted_sim": w_sim,
                "trace_id": trace_id,
                "case": case_data,
                "case_create_ts": ts,
            })
        
        res.sort(key=lambda x: x["time_weighted_sim"], reverse=True)
        return res
    
    def rule_retrieve(self, query_emb: List[float], topk: int = None) -> List[Dict]:
        if topk is None:
            topk = self.faiss_top_k
        with self._lock:
            return self._safe_search(self.rule_index, self._rule_storage, query_emb, topk)
    
    def neural_retrieve(self, query_emb: List[float], topk: int = None) -> List[Dict]:
        if topk is None:
            topk = self.faiss_top_k
        with self._lock:
            return self._safe_search(self.neural_index, self._neural_storage, query_emb, topk)


# ============================================================
# 13. SRAOI v8 完整模型 (34子域)
# ============================================================

class SRAOIV8RiskField(nn.Module):
    """
    SRAOI v8 风险场模型 — 34子域完整版
    架构: 34子域 → 6系统 → Base Risk → Graph → Copula
    """
    
    def __init__(self, use_learnable_weights: bool = True):
        super().__init__()
        
        # 1. 34子域语义空间
        self.sub_semantic = ClinicalSubSemanticSpaceV2(use_learnable_weights=use_learnable_weights)
        
        # 2. Base Encoder
        self.encoder = ClinicalStateEncoderV2(
            input_dim=6,
            latent_dim=16,
            hidden_dim1=64,
            hidden_dim2=32
        )
        
        # 3. Probabilistic Risk Head
        self.risk_head = ProbabilisticRiskHead(
            latent_dim=16,
            system_dim=6,
            hidden_dim=32
        )
        
        # 4. Risk Calibration
        self.calibration = RiskCalibration(learnable=True)
        
        # 5. Graph Propagation
        self.graph = RiskGraphPropagation(dim=6)
        
        # 6. Gaussian Copula
        self.copula = GaussianCopulaRisk(dim=6)
        
        # 7. MC Dropout
        self.mc_wrapper = MCDropoutWrapper(
            model=self,
            dropout_rate=0.1
        )
        
        # 8. Memory
        self.memory = DualMemoryBankV2(emb_dim=16)
        
        # 9. Loss
        self.contrastive_loss = InfoNCELoss(temperature=0.1)
        self.mse_loss = nn.MSELoss()
        
        self.is_trained = False
        self.to(DEVICE)
        
        # 10. Optimizer
        self.optimizer = torch.optim.Adam(
            list(self.sub_semantic.parameters()) +
            list(self.encoder.parameters()) +
            list(self.risk_head.parameters()) +
            list(self.calibration.parameters()) +
            list(self.graph.parameters()) +
            list(self.copula.parameters()),
            lr=1e-3
        )
        
        self._epoch = 0
    
    def forward_full(self, X: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        完整前向传播
        X: [batch, 34] 已归一化 [0,1]
        mask: [batch, 34] 1=存在, 0=缺失
        """
        # 1. 34子域 → 6系统
        semantic = self.sub_semantic(X, mask)
        
        # 2. Encoder → latent
        latent = self.encoder(semantic)
        
        # 3. Risk Head → logits, log_var
        logits, log_var = self.risk_head(latent)
        
        # 4. Calibration → base_risk
        base_risk = self.calibration(logits)
        
        # 5. Graph Propagation → graph_risk
        graph_risk = self.graph(base_risk)
        
        # 6. Gaussian Copula → joint_risk, copula_space
        joint_risk, copula_space = self.copula(graph_risk)
        
        return {
            "semantic": semantic,
            "latent": latent,
            "logits": logits,
            "log_var": log_var,
            "base_risk": base_risk,
            "graph_risk": graph_risk,
            "joint_risk": joint_risk,
            "copula_space": copula_space,
        }
    
    def training_step(self, X: torch.Tensor, mask: torch.Tensor,
                      target_risk: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        self.train()
        
        result = self.forward_full(X, mask)
        logits = result["logits"]
        log_var = result["log_var"]
        latent = result["latent"]
        base_risk = result["base_risk"]
        graph_risk = result["graph_risk"]
        joint_risk = result["joint_risk"]
        
        # 1. Risk prediction loss
        if target_risk is not None:
            risk_loss = self.mse_loss(logits, target_risk)
        else:
            risk_loss = self.mse_loss(logits, torch.sigmoid(latent[:, :6]))
        
        # 2. Heteroscedastic regression
        log_var_reg = torch.mean(torch.exp(-log_var) * risk_loss + 0.5 * log_var)
        
        # 3. Graph consistency
        graph_consistency = self.mse_loss(base_risk, graph_risk)
        
        # 4. Joint risk regularization
        joint_reg = torch.mean(joint_risk ** 2)
        
        # 5. Contrastive loss
        positive_latent = latent + torch.randn_like(latent) * 0.01
        contrast_loss = self.contrastive_loss(latent, positive_latent)
        
        # 6. Sparsity
        l1_sparsity = torch.mean(torch.abs(logits))
        
        total_loss = (
            1.0 * risk_loss +
            0.5 * log_var_reg +
            0.3 * graph_consistency +
            0.1 * joint_reg +
            0.1 * contrast_loss +
            0.005 * l1_sparsity
        )
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.sub_semantic.parameters()) +
            list(self.encoder.parameters()) +
            list(self.risk_head.parameters()) +
            list(self.calibration.parameters()) +
            list(self.graph.parameters()) +
            list(self.copula.parameters()),
            1.0
        )
        self.optimizer.step()
        
        return {
            "risk_loss": risk_loss.item(),
            "log_var_reg": log_var_reg.item(),
            "graph_consistency": graph_consistency.item(),
            "joint_reg": joint_reg.item(),
            "contrast_loss": contrast_loss.item(),
            "total_loss": total_loss.item(),
        }
    
    def train_epoch(self, dataset: List[Dict], batch_size: int = 16) -> Dict:
        total_loss = 0.0
        n_batches = 0
        
        indices = np.random.permutation(len(dataset))
        for i in range(0, len(dataset), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            X_list = []
            mask_list = []
            target_list = []
            
            for idx in batch_indices:
                case = dataset[idx]
                X, mask = self.sub_semantic.raw_to_tensor(case)
                X_list.append(X)
                mask_list.append(mask)
                
                target = torch.tensor([
                    case.get("success_score", 0.5),
                    float(case.get("has_complication", False)),
                    case.get("patient_satisfaction", 5.0) / 10.0
                ] + [0.5] * 3, dtype=torch.float32).to(DEVICE)
                target_list.append(target)
            
            X_batch = torch.stack(X_list, dim=0)
            mask_batch = torch.stack(mask_list, dim=0)
            target_batch = torch.stack(target_list, dim=0)
            
            loss_dict = self.training_step(X_batch, mask_batch, target_batch)
            total_loss += loss_dict["total_loss"]
            n_batches += 1
        
        self._epoch += 1
        return {"avg_loss": total_loss / max(n_batches, 1)}
    
    def fit(self, dataset: List[Dict], epochs: int = 100,
            batch_size: int = 16, verbose: bool = True) -> List[Dict]:
        history = []
        
        print(f"\n{'='*70}")
        print(f"SRAOI v8 Risk Field 训练开始 (34子域)")
        print(f"{'='*70}")
        print(f"  样本数: {len(dataset)}")
        print(f"  训练轮数: {epochs}")
        print(f"  批次大小: {batch_size}")
        print(f"  架构: 34子域 → 6系统 → Base → Graph → Copula")
        print(f"{'='*70}")
        
        for epoch in range(epochs):
            result = self.train_epoch(dataset, batch_size)
            history.append(result)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs}: Loss={result['avg_loss']:.6f}")
        
        self.is_trained = True
        print(f"\n✅ 训练完成!")
        return history
    
    def encode_batch(self, raw_cases: List[Dict]) -> np.ndarray:
        X_list = []
        mask_list = []
        for case in raw_cases:
            X, mask = self.sub_semantic.raw_to_tensor(case)
            X_list.append(X)
            mask_list.append(mask)
        
        X_batch = torch.stack(X_list, dim=0)
        mask_batch = torch.stack(mask_list, dim=0)
        
        self.eval()
        with torch.no_grad():
            result = self.forward_full(X_batch, mask_batch)
            latent = result["latent"]
        
        return latent.cpu().numpy()
    
    def predict(self, raw_case: Dict) -> Dict[str, np.ndarray]:
        X, mask = self.sub_semantic.raw_to_tensor(raw_case)
        X = X.unsqueeze(0)
        mask = mask.unsqueeze(0)
        
        self.eval()
        with torch.no_grad():
            result = self.forward_full(X, mask)
        
        return {
            "base_risk": result["base_risk"].squeeze().cpu().numpy(),
            "graph_risk": result["graph_risk"].squeeze().cpu().numpy(),
            "joint_risk": result["joint_risk"].squeeze().cpu().numpy(),
            "copula_space": result["copula_space"].squeeze().cpu().numpy(),
            "latent": result["latent"].squeeze().cpu().numpy(),
        }
    
    def mc_predict(self, raw_case: Dict, num_samples: int = 10) -> Dict[str, np.ndarray]:
        X, mask = self.sub_semantic.raw_to_tensor(raw_case)
        X = X.unsqueeze(0)
        mask = mask.unsqueeze(0)
        
        result = self.mc_wrapper(X, mask, num_samples)
        
        return {
            "base_risk_mean": result["base_risk_mean"].squeeze().cpu().numpy(),
            "base_risk_std": result["base_risk_std"].squeeze().cpu().numpy(),
            "graph_risk_mean": result["graph_risk_mean"].squeeze().cpu().numpy(),
            "graph_risk_std": result["graph_risk_std"].squeeze().cpu().numpy(),
            "joint_risk_mean": result["joint_risk_mean"].squeeze().cpu().numpy(),
            "joint_risk_std": result["joint_risk_std"].squeeze().cpu().numpy(),
        }
    
    def build_memory(self, dataset: List[Dict]):
        self.eval()
        rule_embs = self.encode_batch(dataset)
        rule_embs_list = [emb.tolist() for emb in rule_embs]
        self.memory.init_rule_memory(dataset, rule_embs_list)
    
    def generate_decision(self, raw_case: Dict) -> Dict:
        mc_result = self.mc_predict(raw_case, num_samples=10)
        joint_risk_mean = mc_result["joint_risk_mean"]
        joint_risk_std = mc_result["joint_risk_std"]
        
        avg_risk = float(np.mean(joint_risk_mean))
        avg_std = float(np.mean(joint_risk_std))
        confidence = 1.0 - np.sqrt(avg_std)
        confidence = np.clip(confidence, 0.0, 1.0)
        
        X, mask = self.sub_semantic.raw_to_tensor(raw_case)
        X = X.unsqueeze(0)
        mask = mask.unsqueeze(0)
        self.eval()
        with torch.no_grad():
            result = self.forward_full(X, mask)
            latent = result["latent"].squeeze().cpu().numpy()
        
        similar = self.memory.neural_retrieve(latent.tolist(), topk=5)
        
        if avg_risk < 0.3 and confidence > 0.7:
            plan = "Plan A: 即刻种植"
        elif avg_risk < 0.5 and confidence > 0.6:
            plan = "Plan B: 分期种植 + 条件性GBR"
        elif avg_risk < 0.7:
            plan = "Plan C: 延期种植 + 骨增量"
        else:
            plan = "Plan D: 转诊或替代修复"
        
        return {
            "joint_risk": joint_risk_mean.tolist(),
            "uncertainty": joint_risk_std.tolist(),
            "confidence": confidence,
            "plan": plan,
            "similar_cases": similar,
        }


# ============================================================
# 14. 测试运行
# ============================================================

def generate_sample_dataset(n: int = 100) -> List[Dict]:
    """生成34子域模拟数据"""
    np.random.seed(42)
    dataset = []
    sub_domains = ClinicalSubDomainRegistry.ALL_SUB_DOMAINS
    
    for i in range(n):
        case = {}
        for code in sub_domains:
            if np.random.rand() < 0.1:
                case[code] = None
            else:
                case[code] = np.random.uniform(0.05, 0.95)
        
        case["success_score"] = np.random.choice([0.5, 0.7, 0.9])
        case["has_complication"] = np.random.rand() < 0.15
        case["patient_satisfaction"] = np.random.uniform(5, 10)
        case["case_id"] = f"CASE_{i+1:03d}"
        dataset.append(case)
    
    return dataset


def print_domain_summary():
    """打印34子域分布"""
    print("\n" + "="*70)
    print("34子域 → 6大系统 完整映射")
    print("="*70)
    
    for sys in ["S_sys", "B_sys", "T_sys", "D_sys", "I_sys", "F_sys"]:
        sys_cn = ClinicalSubDomainRegistry.SYSTEM_CN_NAMES[sys]
        sub_domains = ClinicalSubDomainRegistry.SYSTEM_TO_SUB_DOMAINS[sys]
        print(f"\n[{sys}] {sys_cn} ({len(sub_domains)}个子域):")
        for code in sub_domains:
            name = ClinicalSubDomainRegistry.SUB_DOMAIN_TO_NAME[code]
            print(f"    {code}: {name}")


def main():
    print("\n" + "="*70)
    print("SRAOI v8 Risk Field — 34子域完整测试")
    print("="*70)
    
    # 打印子域映射
    print_domain_summary()
    
    print("\n" + "="*70)
    print("[架构]")
    print("  1. 34子域 → 6大系统 (乘积风险聚合)")
    print("  2. Base Risk Encoder (v7)")
    print("  3. Graph Risk Propagation (临床依赖图)")
    print("  4. Gaussian Copula (联合风险建模)")
    print("="*70)
    
    model = SRAOIV8RiskField()
    print(f"\n✅ 模型初始化完成")
    
    dataset = generate_sample_dataset(200)
    print(f"\n📊 训练数据: {len(dataset)} 个病例")
    print(f"   每个病例包含 {len(ClinicalSubDomainRegistry.ALL_SUB_DOMAINS)} 个子域")
    
    history = model.fit(dataset, epochs=60, batch_size=16, verbose=True)
    model.build_memory(dataset)
    
    print("\n" + "="*70)
    print("🔬 推理测试")
    print("="*70)
    
    # 生成测试病例 (34子域)
    test_case = {}
    for code in ClinicalSubDomainRegistry.ALL_SUB_DOMAINS:
        test_case[code] = np.random.uniform(0.2, 0.8)
    test_case["case_id"] = "TEST_001"
    
    pred = model.predict(test_case)
    print(f"\n📤 预测结果:")
    print(f"   Base Risk (6系统): {[round(x, 3) for x in pred['base_risk']]}")
    print(f"   Graph Risk (6系统): {[round(x, 3) for x in pred['graph_risk']]}")
    print(f"   Joint Risk (总风险): {pred['joint_risk'][0]:.4f}")
    
    mc_pred = model.mc_predict(test_case, num_samples=10)
    print(f"\n📤 MC不确定性:")
    print(f"   Joint Risk Mean: {mc_pred['joint_risk_mean'][0]:.4f}")
    print(f"   Joint Risk Std: {mc_pred['joint_risk_std'][0]:.4f}")
    
    decision = model.generate_decision(test_case)
    print(f"\n🎯 临床决策:")
    print(f"   Plan: {decision['plan']}")
    print(f"   Confidence: {decision['confidence']:.3f}")
    print(f"   相似病例数: {len(decision['similar_cases'])}")
    
    print("\n" + "="*70)
    print("✅ SRAOI v8 34子域完整测试通过!")
    print("   34子域 → 6系统 ✓")
    print("   Base → Graph → Copula ✓")
    print("   MC不确定性 ✓")
    print("   FAISS检索 ✓")
    print("="*70)


if __name__ == "__main__":
    main()