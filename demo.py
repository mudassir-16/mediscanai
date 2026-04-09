"""
Demo script to test the inference system
"""
import subprocess
import os

# Test image path
test_image = r"data\real\rare_disease\person1000_bacteria_2931.jpeg"

if not os.path.exists(test_image):
    print("❌ Test image not found. Please ensure the data is organized.")
    exit(1)

print("🧪 Running inference demo...\n")

# Run prediction with explanation
cmd = f'python predict.py "{test_image}" --explain results/demo_explanation.png'
subprocess.run(cmd, shell=True)

print("\n✓ Demo complete! Check results/demo_explanation.png for the visual explanation.")
