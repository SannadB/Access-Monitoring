import sys
sys.path.append("../")

import requests
from requests import HTTPError
from datetime import datetime
from typing import List, Dict, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
LOCATION_ID = "LOCATION_001"

from configs.config import (
    base_url,
    headers,
    logger,
    user_mail,
    user_password,
    access_monitoring_endpoint
)
from dependency import get_current_user, get_timezone_format

def post_employee_detection(
    employee_id: str,
    employee_name: str,
    confidence: float,
    timestamp: str,
    location_id: str,
    camera_id: str,
    frame=None,
    image_url: Optional[str] = None,
    is_save: bool = True
) -> Optional[requests.Response]:
    """
    Post detected employee information to the API.
    
    Args:
        employee_id: Unique identifier for the employee
        employee_name: Name of the detected employee
        confidence: Recognition confidence score (0-1)
        timestamp: Detection timestamp
        location_id: Location/building identifier
        camera_id: Camera/stream identifier
        frame: Optional frame for additional processing
        image_url: Optional URL to stored image
        is_save: Whether to actually save to API
        
    Returns:
        Response object or None
    """
    try:
        if not is_save:
            logger.info("Save is disabled. Skipping API post.")
            return None

        data = {
            "employee_id": employee_id,
            "employee_name": employee_name,
            "confidence": round(confidence, 4),
            "timestamp": datetime.now().isoformat(),
            "location_id": location_id,
            "camera_id": camera_id,
            "detection_type": "face_recognition"
        }
        
        if image_url:
            data["image_url"] = image_url

        full_url = f"{base_url}{access_monitoring_endpoint}/"
        
        logger.info("-" * 50)
        logger.info(f"Posting employee detection: {data}")
        logger.info("-" * 50)
        
        response = requests.post(full_url, json=data, headers=headers, timeout=5)
        response.raise_for_status()
        
        logger.info(f"Employee detection saved successfully. Status: {response.status_code}")
        return response

    except requests.Timeout:
        logger.error("Request timeout while posting employee detection")
        raise HTTPError("Request timeout")
    except requests.RequestException as e:
        logger.error(f"Request error: {str(e)}")
        raise HTTPError(f"Request error: {str(e)}")
    except ValueError as e:
        logger.error(f"Value error: {str(e)}")
        raise HTTPError(f"Value error: {str(e)}")


def post_batch_employee_detections(
    detections: List[Dict],
    location_id: str,
    camera_id: str,
    is_save: bool = True
) -> Optional[requests.Response]:
    """
    Post multiple employee detections in a single batch request.
    More efficient for multiple detections in the same frame.
    
    Args:
        detections: List of detection dictionaries with keys:
                   - employee_id
                   - employee_name
                   - confidence
                   - bbox (optional)
        location_id: Location identifier
        camera_id: Camera/stream identifier
        is_save: Whether to actually save to API
        
    Returns:
        Response object or None
    """
    try:
        if not is_save:
            logger.info("Save is disabled. Skipping batch API post.")
            return None

        timestamp = get_timezone_format()
        
        data = {
            "timestamp": timestamp,
            "location_id": location_id,
            "camera_id": camera_id,
            "detections": [
                {
                    "employee_id": det["employee_id"],
                    "employee_name": det["employee_name"],
                    "confidence": round(det["confidence"], 4),
                    "bbox": det.get("bbox")
                }
                for det in detections
            ],
            "total_count": len(detections)
        }

        full_url = f"{base_url}{access_monitoring_endpoint}/batch/"
        
        logger.info("-" * 50)
        logger.info(f"Posting batch detections: {len(detections)} employees")
        logger.info("-" * 50)
        
        response = requests.post(full_url, json=data, headers=headers, timeout=5)
        response.raise_for_status()
        
        logger.info(f"Batch detections saved successfully. Status: {response.status_code}")
        return response

    except requests.Timeout:
        logger.error("Request timeout while posting batch detections")
        raise HTTPError("Request timeout")
    except requests.RequestException as e:
        logger.error(f"Request error: {str(e)}")
        raise HTTPError(f"Request error: {str(e)}")
    except ValueError as e:
        logger.error(f"Value error: {str(e)}")
        raise HTTPError(f"Value error: {str(e)}")


def post_unknown_face_detection(
    timestamp: str,
    location_id: str,
    camera_id: str,
    frame=None,
    image_url: Optional[str] = None,
    is_save: bool = True
) -> Optional[requests.Response]:
    """
    Post unknown/unrecognized face detection to API.
    Useful for security monitoring or enrollment purposes.
    
    Args:
        timestamp: Detection timestamp
        location_id: Location identifier
        camera_id: Camera/stream identifier
        frame: Optional frame for additional processing
        image_url: Optional URL to stored image
        is_save: Whether to actually save to API
        
    Returns:
        Response object or None
    """
    try:
        if not is_save:
            return None

        data = {
            "timestamp": timestamp,
            "location_id": location_id,
            "camera_id": camera_id,
            "detection_type": "unknown_face",
            "status": "unrecognized"
        }
        
        if image_url:
            data["image_url"] = image_url

        full_url = f"{base_url}{access_monitoring_endpoint}/unknown/"
        
        logger.info(f"Posting unknown face detection: {data}")
        
        response = requests.post(full_url, json=data, headers=headers, timeout=5)
        response.raise_for_status()
        
        logger.info(f"Unknown face detection saved. Status: {response.status_code}")
        return response

    except requests.RequestException as e:
        logger.error(f"Request error: {str(e)}")
        raise HTTPError(f"Request error: {str(e)}")
    except ValueError as e:
        logger.error(f"Value error: {str(e)}")
        raise HTTPError(f"Value error: {str(e)}")


# Test functions for debugging
def test_post_employee_detection(
    employee_id: str,
    employee_name: str,
    confidence: float,
    is_save: bool = False
):
    """Test function to verify data without actually posting to API"""
    if not is_save:
        return
    
    print("=" * 60)
    print("TEST: Would send the following data to API:")
    print("-" * 60)
    print(f"Employee ID: {employee_id}")
    print(f"Employee Name: {employee_name}")
    print(f"Confidence: {confidence}")
    print(f"Timestamp: {get_timezone_format()}")
    print(f"Location ID: {LOCATION_ID}")
    print("=" * 60)


if __name__ == "__main__":
    print("Testing router.py functions...\n")
    
    test_post_employee_detection(
        employee_id="EMP001",
        employee_name="John Doe",
        confidence=0.95,
        is_save=True
    )