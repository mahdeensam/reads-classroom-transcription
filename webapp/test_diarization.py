#!/usr/bin/env python3
"""
Test script to verify speaker diarization works without errors
"""

import os
import sys

# Set environment variables BEFORE importing anything
os.environ['PYTHONWARNINGS'] = 'ignore::UserWarning'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

print("=" * 60)
print("Testing Speaker Diarization Setup")
print("=" * 60)

# Test 1: Import torch
print("\n1. Testing PyTorch import...")
try:
    import torch
    print(f"   ✅ PyTorch {torch.__version__} imported")
    
    # Monkey patch torch.load to use weights_only=False
    _original_torch_load = torch.load
    def _patched_torch_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)
    torch.load = _patched_torch_load
    print("   ✅ Patched torch.load for compatibility")
    
    # Configure safe globals
    if hasattr(torch, 'serialization'):
        try:
            torch.serialization.add_safe_globals(['omegaconf.listconfig.ListConfig'])
            torch.serialization.add_safe_globals(['omegaconf.dictconfig.DictConfig'])
            print("   ✅ Safe globals configured")
        except:
            print("   ⚠️  Could not configure safe globals (may cause warnings)")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    sys.exit(1)

# Test 2: Import pyannote
print("\n2. Testing pyannote.audio import...")
try:
    from pyannote.audio import Pipeline
    print("   ✅ pyannote.audio imported")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    print("   Run: pip install pyannote.audio")
    sys.exit(1)

# Test 3: Check HF token
print("\n3. Checking HuggingFace token...")
from ai_transcriber import HF_TOKEN
if HF_TOKEN and HF_TOKEN != "your-hf-token-here":
    print(f"   ✅ Token found: {HF_TOKEN[:15]}...")
else:
    print("   ❌ No token found")
    sys.exit(1)

# Test 4: Load pipeline
print("\n4. Testing pipeline loading...")
try:
    print("   Loading pyannote/speaker-diarization-3.1...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HF_TOKEN
    )
    print("   ✅ Pipeline loaded successfully!")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    if "gated" in str(e).lower() or "access" in str(e).lower():
        print("   Accept license: https://huggingface.co/pyannote/speaker-diarization-3.1")
    sys.exit(1)

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print("\nYour speaker diarization setup is working correctly.")
print("You can now start the server with: python app.py")