# import sys
# import cv2
# from multiprocessing import Process, cpu_count, set_start_method
# import requests
# from requests import HTTPError
# import time

# sys.path.append("../")

# from detections import FaceDetector
# from recognition import FaceRecognizer
# from read_streams import ReadStreams


# def get_multiple_streams(stream_link, core_id=0, testing=False):

#     # IMPORTANT: Initialize models inside the process
#     detector = FaceDetector()
#     face_recognition_system = FaceRecognizer(embeddings_path="./embed.pkl")

#     stream_reader = ReadStreams(stream_link)

#     try:
#         while True:
#             frame, status = stream_reader.read_streams()

#             if status == "skip":
#                 #time.sleep(0.001)
#                 continue

#             if status == "eof":
#                 break

#             resized_frame = cv2.resize(frame, (640, 640))
#             results = detector.detect_faces(resized_frame)

#             img = resized_frame

#             if results:
#                 recognitions = face_recognition_system.recognize_faces(results)
#                 img = face_recognition_system.draw_results(
#                     resized_frame.copy(),
#                     recognitions
#                 )

#             cv2.imshow(f"Stream {core_id}: {stream_link}", img)

#             if cv2.waitKey(1) & 0xFF == ord("q"):
#                 break

#     except requests.RequestException as e:
#         print(f"[ERROR] {e}")
#         raise HTTPError(f"Request error: {str(e)}")

#     finally:
#         stream_reader.release()
#         cv2.destroyAllWindows()


# def main(stream_urls, testing=False):
#     num_cores = cpu_count()
#     print(f"Number of CPU cores available: {num_cores}")

#     processes = []

#     for idx, stream in enumerate(stream_urls):
#         p = Process(
#             target=get_multiple_streams,
#             args=(stream, idx % num_cores, testing),
#             daemon=False
#         )
#         print(f"Starting stream: {stream}, idx: {idx}")
#         p.start()
#         processes.append(p)

#     for p in processes:
#         p.join()


# if __name__ == "__main__":
#     try:
#         set_start_method("spawn")
#     except RuntimeError:
#         pass

#     stream_urls = [
#         "./videos/meeting_room.mp4"
#     ]
#     main(stream_urls=stream_urls)



import sys
import cv2
from multiprocessing import Process, cpu_count, set_start_method
import requests
from requests import HTTPError
import time

sys.path.append("../")

from detections import FaceDetector
from recognition import FaceRecognizer
from streams import ReadStreams


def get_multiple_streams(stream_link, core_id=0, testing=False):
    """
    Per-process entrypoint: initializes detector & recognizer inside the process
    (so CUDA contexts are created in the child), reads frames, and displays results.
    NOTE: no downscaling/resizing is performed here — full-resolution frames
    are passed to the detector to preserve maximum accuracy.
    """
    # Initialize models inside the process (important for CUDA/multiprocessing)
    detector = FaceDetector()
    face_recognition_system = FaceRecognizer(embeddings_path="./embed.pkl")

    stream_reader = ReadStreams(stream_link)

    try:
        while True:
            frame, status = stream_reader.read_streams()

            # Throttle/skip tick -> not an EOF; continue loop
            if status == "skip":
                # short sleep to avoid busy looping and give CPU a tiny yield
                #time.sleep(0.0005)
                continue

            # End of stream
            if status == "eof":
                break

            # Feed full-resolution frame to detector (no resizing to preserve accuracy)
            img_in = frame  # BGR numpy array

            # Detection
            results = detector.detect_faces(img_in)

            # Default image to display: original frame (optionally annotate copy)
            display_img = img_in.copy()

            if results:
                # Recognize + draw results
                recognitions = face_recognition_system.recognize_faces(results)
                display_img = face_recognition_system.draw_results(display_img, recognitions)

            # Show the processed frame
            cv2.imshow(f"Stream {core_id}: {stream_link}", display_img)

            # Press 'q' to quit this window/process
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except requests.RequestException as e:
        print(f"[ERROR] {e}")
        raise HTTPError(f"Request error: {str(e)}")

    finally:
        # ensure resources are released
        try:
            stream_reader.release()
        except Exception:
            pass
        cv2.destroyAllWindows()


def main(stream_urls, testing=False):
    num_cores = cpu_count()
    print(f"Number of CPU cores available: {num_cores}")

    processes = []

    for idx, stream in enumerate(stream_urls):
        p = Process(
            target=get_multiple_streams,
            args=(stream, idx % num_cores, testing),
            daemon=False
        )
        print(f"Starting stream: {stream}, idx: {idx}")
        p.start()
        processes.append(p)

    for p in processes:
        p.join()


if __name__ == "__main__":
    # Use 'spawn' to avoid CUDA/fork problems on some platforms
    try:
        set_start_method("spawn")
    except RuntimeError:
        pass

    stream_urls = [
        "./videos/meeting_room.mp4"
    ]
    main(stream_urls=stream_urls)
