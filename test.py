import torch
import torch.nn.functional as F
import sys
import numpy as np
import os
from PIL import Image
from Code.lib.model import SPNet
from Code.utils.data import test_dataset_no_gt
from Code.utils.options import opt

def main():
    # Set device for test
    if opt.gpu_id == '0':
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        print('USE GPU 0')

    # Load the model
    model = SPNet(32, 50)
    model_path = '/hy-tmp/output/checkpoint.pth'
    if not os.path.exists(model_path):
        print(f"Error: Model checkpoint not found at {model_path}")
        print("Please run the training script first to generate the checkpoint.")
        sys.exit(1)

    model.load_state_dict(torch.load(model_path))
    model.cuda()
    model.eval()

    # Set up paths for testing
    image_root = opt.test_rgb_root
    depth_root = opt.test_depth_root
    save_path = '/hy-tmp/output/predictions/'

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Load the test dataset
    test_loader = test_dataset_no_gt(image_root, depth_root, opt.trainsize)

    print(f"Found {test_loader.size} images to test.")

    for i in range(test_loader.size):
        image, depth, name, original_image = test_loader.load_data()

        image = image.cuda()
        depth = depth.cuda()

        with torch.no_grad():
            # Run inference
            pre_res = model(image, depth)
            res = pre_res[2]

            # Upsample to original image size
            original_size = (original_image.height, original_image.width)
            res = F.interpolate(res, size=original_size, mode='bilinear', align_corners=False)

            # Post-process the output
            res = res.sigmoid().data.cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        # Save the prediction as a PNG file
        prediction_path = os.path.join(save_path, name)
        print(f'Saving prediction to: {prediction_path}')

        # Convert to a savable format (uint8) and use Pillow to save
        prediction_img = Image.fromarray((res * 255).astype(np.uint8))
        prediction_img.save(prediction_path)

    print('Test Done!')

if __name__ == "__main__":
    main()