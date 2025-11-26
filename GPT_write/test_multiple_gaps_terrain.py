#!/usr/bin/env python3
"""Simple test script to verify the multiple_gaps_terrain function works correctly."""

import numpy as np
import sys
sys.path.insert(0, '/home/jaxon/jumping_cod-master')

from isaacgym import terrain_utils

def test_multiple_gaps_terrain():
    """Test the multiple_gaps_terrain function."""
    print("Testing multiple_gaps_terrain function...")
    
    # Create a test terrain
    terrain = terrain_utils.SubTerrain(
        "test_terrain",
        width=256,
        length=256,
        vertical_scale=0.005,
        horizontal_scale=0.05
    )
    
    print(f"Terrain created with dimensions: {terrain.width} x {terrain.length}")
    print(f"Horizontal scale: {terrain.horizontal_scale}m, Vertical scale: {terrain.vertical_scale}m")
    
    # Test with different numbers of gaps
    test_cases = [
        {"gap_size": 0.15, "gap_distance": 0.45, "num_gaps": 1},
        {"gap_size": 0.15, "gap_distance": 0.45, "num_gaps": 5},
        {"gap_size": 0.15, "gap_distance": 0.45, "num_gaps": 10},
    ]
    
    for test_case in test_cases:
        terrain = terrain_utils.SubTerrain(
            "test_terrain",
            width=256,
            length=256,
            vertical_scale=0.005,
            horizontal_scale=0.05
        )
        
        from src.envs.terrain import multiple_gaps_terrain
        
        try:
            multiple_gaps_terrain(
                terrain,
                gap_size=test_case["gap_size"],
                gap_distance=test_case["gap_distance"],
                num_gaps=test_case["num_gaps"],
                gap_depth=0.4,
                platform_size=3.5
            )
            
            height_min = np.min(terrain.height_field_raw)
            height_max = np.max(terrain.height_field_raw)
            height_range = height_max - height_min
            
            print(f"✓ Test passed: {test_case['num_gaps']} gaps")
            print(f"  Height range: {height_min} to {height_max} (range: {height_range})")
            print(f"  Height field shape: {terrain.height_field_raw.shape}")
            
        except Exception as e:
            print(f"✗ Test failed: {test_case['num_gaps']} gaps")
            print(f"  Error: {e}")
            return False
    
    print("\nAll tests passed successfully!")
    return True

if __name__ == "__main__":
    success = test_multiple_gaps_terrain()
    sys.exit(0 if success else 1)
