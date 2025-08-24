import cv2
import numpy as np
import matplotlib.pyplot as plt

def detect_joint_angle(image_path, show_visual=True):
    img = cv2.imread(image_path)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(img_gray, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) >= 2:
        cnt1 = max(contours, key=cv2.contourArea)
        contours = list(contours)  # Ensure it's a list
        contours.remove(cnt1)
        cnt2 = max(contours, key=cv2.contourArea)

        # Compute centroids
        M1 = cv2.moments(cnt1)
        M2 = cv2.moments(cnt2)

        if M1["m00"] != 0 and M2["m00"] != 0:
            cx1, cy1 = int(M1["m10"]/M1["m00"]), int(M1["m01"]/M1["m00"])
            cx2, cy2 = int(M2["m10"]/M2["m00"]), int(M2["m01"]/M2["m00"])

            # Calculate angle in degrees
            angle_rad = np.arctan2(cy2 - cy1, cx2 - cx1)
            angle_deg = abs(np.degrees(angle_rad))

            if show_visual:
                # Draw contours and centroids
                display = img.copy()
                cv2.drawContours(display, [cnt1, cnt2], -1, (255, 0, 0), 2)
                cv2.circle(display, (cx1, cy1), 6, (0, 255, 0), -1)
                cv2.circle(display, (cx2, cy2), 6, (0, 0, 255), -1)
                cv2.line(display, (cx1, cy1), (cx2, cy2), (0, 255, 255), 2)

                # Annotate angle
                mid_x, mid_y = (cx1 + cx2) // 2, (cy1 + cy2) // 2
                cv2.putText(display, f'Angle: {angle_deg:.2f}°', (mid_x + 10, mid_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Convert BGR to RGB for matplotlib display
                display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                plt.figure(figsize=(6,6))
                plt.imshow(display_rgb)
                plt.title("Joint Angle Visualization")
                plt.axis('off')
                plt.show()

            return round(angle_deg, 2)

    return None
