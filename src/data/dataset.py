import os
import torch
from torch.utils.data import Dataset

class CachedDataset(Dataset):
    """
    Dataset that loads pre-cached teacher outputs from disk.
    Supports both:
    1. Single file cache (legacy - may cause OOM)
    2. Batch-wise cache (streaming - memory safe)
    """
    def __init__(self, cache_path_or_dir):
        """
        Args:
            cache_path_or_dir: Either:
                - Path to single cache file (legacy)
                - Path to cache directory with batch files (streaming)
        """
        # Check if it's a directory (streaming mode)
        if os.path.isdir(cache_path_or_dir):
            self.mode = 'streaming'
            self._init_streaming(cache_path_or_dir)
        else:
            # Single file mode (legacy)
            self.mode = 'single_file'
            self._init_single_file(cache_path_or_dir)
    
    def _init_streaming(self, cache_dir):
        """Initialize for streaming mode (batch files)"""
        # Load metadata
        parent_dir = os.path.dirname(cache_dir)
        metadata_path = os.path.join(parent_dir, "cached_forget_metadata.pt")
        
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}\n"
                "Please run: python scripts/02_cache_teacher_outputs_streaming.py"
            )
        
        self.metadata = torch.load(metadata_path)
        self.batch_files = self.metadata['batch_files']
        self.batch_size = self.metadata['batch_size']
        self.num_samples = self.metadata['total_samples']
        
        # Verify batch files exist
        missing_files = [f for f in self.batch_files if not os.path.exists(f)]
        if missing_files:
            raise FileNotFoundError(
                f"Missing {len(missing_files)} batch files. "
                "Please re-run caching script."
            )
        
        print(f"   ✓ CachedDataset (streaming mode)")
        print(f"      Batches: {len(self.batch_files)}")
        print(f"      Samples: {self.num_samples}")
    
    def _init_single_file(self, cache_path):
        """Initialize for single file mode (legacy)"""
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Cache file not found: {cache_path}")
        
        # Load entire file (may cause OOM!)
        print(f"   ⚠️  Loading entire cache file (may use lots of RAM)")
        self.data = torch.load(cache_path)
        self.num_samples = len(self.data['input_ids'])
        
        print(f"   ✓ CachedDataset (single file mode)")
        print(f"      Samples: {self.num_samples}")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        if self.mode == 'streaming':
            return self._getitem_streaming(idx)
        else:
            return self._getitem_single_file(idx)
    
    def _getitem_streaming(self, idx):
        """Get item from batch files (memory efficient)"""
        # Calculate which batch file contains this sample
        batch_idx = idx // self.batch_size
        in_batch_idx = idx % self.batch_size
        
        # Load only the required batch file
        batch_file = self.batch_files[batch_idx]
        batch_data = torch.load(batch_file)
        
        # Extract the specific sample
        sample = {
            'input_ids': batch_data['input_ids'][in_batch_idx],
            'attention_mask': batch_data['attention_mask'][in_batch_idx],
            'teacher_logits': batch_data['teacher_logits'][in_batch_idx],
            'teacher_features': batch_data['teacher_features'][in_batch_idx],
            'is_forget': batch_data.get('is_forget', torch.tensor(True))[in_batch_idx] # [추가] 저장된 is_forget 로드 (없으면 True로 가정)
        }
        
        return sample
    
    def _getitem_single_file(self, idx):
        """Get item from single file (legacy)"""
        return {
            'input_ids': self.data['input_ids'][idx],
            'attention_mask': self.data['attention_mask'][idx],
            'teacher_logits': self.data['teacher_logits'][idx],
            'teacher_features': self.data['teacher_features'][idx]
        }

class UnlearningDataset(Dataset):
    # [수정] is_forget_list 인자 추가
    def __init__(self, texts, tokenizer, is_forget_list=None, max_length=512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_forget_list = is_forget_list # True(Forget) or False(Retain)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encodings = self.tokenizer(
            text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt"
        )
        
        item = {
            "input_ids": encodings["input_ids"].squeeze(0),
            "attention_mask": encodings["attention_mask"].squeeze(0),
            "labels": encodings["input_ids"].squeeze(0),
        }
        
        # [수정] is_forget 정보 추가
        if self.is_forget_list is not None:
            item['is_forget'] = torch.tensor(self.is_forget_list[idx], dtype=torch.bool)
        else:
            # 기본값: 모두 Forget 데이터로 간주 (기존 호환성)
            item['is_forget'] = torch.tensor(True, dtype=torch.bool)
            
        return item

def collate_fn(batch):
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    
    # [수정] is_forget 콜레이트 추가
    result = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    if 'is_forget' in batch[0]:
        result['is_forget'] = torch.stack([item['is_forget'] for item in batch])
        
    return result

# Collate function for CachedDataset
# cached_collate_fn 수정
def cached_collate_fn(batch):
    result = {
        'input_ids': torch.stack([s['input_ids'] for s in batch]),
        'attention_mask': torch.stack([s['attention_mask'] for s in batch]),
        'teacher_logits': torch.stack([s['teacher_logits'] for s in batch]),
        'teacher_features': torch.stack([s['teacher_features'] for s in batch])
    }
    # [추가]
    if 'is_forget' in batch[0]:
        result['is_forget'] = torch.stack([s['is_forget'] for s in batch])
    return result