import cv2

def segment_characters(binary):
    """Find separate character regions from left to right."""
    contours, _ = cv2.findContours(
        binary.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w >= 4 and h >= 8:
            boxes.append((x, y, w, h))

    boxes.sort(key=lambda item: item[0])

    characters = [
        binary[y:y+h, x:x+w]
        for x, y, w, h in boxes
    ]

    return characters, boxes
