import numpy as np
from collections import OrderedDict
from scipy.spatial.distance import cosine
import cv2


class Track:
    """Represents a single tracked object"""
    
    def __init__(self, track_id, bbox, embedding, name=None, confidence=0.0):
        self.track_id = track_id
        self.bbox = bbox  # (x1, y1, x2, y2)
        self.embedding = embedding
        self.name = name
        self.confidence = confidence
        self.age = 0  # frames since last update
        self.hits = 1  # consecutive detections
        self.time_since_update = 0
        self.state = 'tentative'  # tentative, confirmed, deleted
        
    def update(self, bbox, embedding, name=None, confidence=0.0):
        """Update track with new detection"""
        self.bbox = bbox
        self.embedding = embedding
        self.name = name
        self.confidence = confidence
        self.hits += 1
        self.time_since_update = 0
        
        if self.hits >= 3:  # Confirm track after 3 consecutive hits
            self.state = 'confirmed'
    
    def mark_missed(self):
        """Mark track as missed in current frame"""
        self.time_since_update += 1
        if self.time_since_update > 30:  # Delete after 30 frames without detection
            self.state = 'deleted'


class FaceTracker:
    """
    Simple tracking system for faces using IOU and embedding similarity.
    Alternative to DeepSORT but easier to integrate without external dependencies.
    """
    
    def __init__(
        self, 
        max_age=30,  # Max frames to keep track alive without detection
        min_hits=3,  # Min consecutive detections to confirm track
        iou_threshold=0.3,  # IOU threshold for matching
        embedding_threshold=0.6  # Embedding distance threshold
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.embedding_threshold = embedding_threshold
        
        self.tracks = OrderedDict()
        self.next_id = 1
        self.frame_count = 0
        
    def _compute_iou(self, bbox1, bbox2):
        """Compute Intersection over Union between two bboxes"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersection area
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        inter_area = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union area
        bbox1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        bbox2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def _compute_embedding_distance(self, emb1, emb2):
        """Compute cosine distance between embeddings"""
        emb1_norm = emb1 / np.linalg.norm(emb1)
        emb2_norm = emb2 / np.linalg.norm(emb2)
        return cosine(emb1_norm, emb2_norm)
    
    def _match_detections_to_tracks(self, detections):
        """
        Match detections to existing tracks using IOU and embedding similarity
        
        Returns:
            matches: list of (track_id, detection_idx) tuples
            unmatched_detections: list of detection indices
            unmatched_tracks: list of track_ids
        """
        if len(self.tracks) == 0:
            return [], list(range(len(detections))), []
        
        if len(detections) == 0:
            return [], [], list(self.tracks.keys())
        
        # Compute cost matrix (IOU + embedding similarity)
        cost_matrix = np.zeros((len(self.tracks), len(detections)))
        
        track_ids = list(self.tracks.keys())
        for t_idx, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            for d_idx, det in enumerate(detections):
                # Compute IOU
                iou = self._compute_iou(track.bbox, det['bbox'])
                
                # Compute embedding distance
                emb_dist = self._compute_embedding_distance(
                    track.embedding, 
                    det['embedding']
                )
                
                # Combined cost (lower is better)
                # Use IOU similarity (1 - IOU gives distance)
                # Weight: 70% embedding, 30% IOU
                cost = 0.7 * emb_dist + 0.3 * (1 - iou)
                cost_matrix[t_idx, d_idx] = cost
        
        # Simple greedy matching (can be replaced with Hungarian algorithm)
        matches = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(range(len(track_ids)))
        
        # Find best matches
        while True:
            if len(unmatched_tracks) == 0 or len(unmatched_detections) == 0:
                break
            
            # Find minimum cost
            min_cost = float('inf')
            min_t_idx = -1
            min_d_idx = -1
            
            for t_idx in unmatched_tracks:
                for d_idx in unmatched_detections:
                    if cost_matrix[t_idx, d_idx] < min_cost:
                        min_cost = cost_matrix[t_idx, d_idx]
                        min_t_idx = t_idx
                        min_d_idx = d_idx
            
            # Check if match is valid (below threshold)
            if min_cost < self.embedding_threshold:
                track_id = track_ids[min_t_idx]
                matches.append((track_id, min_d_idx))
                unmatched_tracks.remove(min_t_idx)
                unmatched_detections.remove(min_d_idx)
            else:
                break
        
        # Convert unmatched_tracks indices to track_ids
        unmatched_track_ids = [track_ids[idx] for idx in unmatched_tracks]
        
        return matches, unmatched_detections, unmatched_track_ids
    
    def update(self, detections):
        """
        Update tracker with new detections
        
        Args:
            detections: List of dicts with 'bbox', 'embedding', 'name', 'confidence'
                       bbox format: (x1, y1, x2, y2)
        
        Returns:
            List of confirmed tracks with 'track_id', 'bbox', 'name', 'confidence'
        """
        self.frame_count += 1
        
        # Match detections to existing tracks
        matches, unmatched_dets, unmatched_tracks = self._match_detections_to_tracks(detections)
        
        # Update matched tracks
        for track_id, det_idx in matches:
            det = detections[det_idx]
            self.tracks[track_id].update(
                det['bbox'],
                det['embedding'],
                det['name'],
                det['confidence']
            )
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            new_track = Track(
                self.next_id,
                det['bbox'],
                det['embedding'],
                det['name'],
                det['confidence']
            )
            self.tracks[self.next_id] = new_track
            self.next_id += 1
        
        # Mark unmatched tracks as missed
        for track_id in unmatched_tracks:
            self.tracks[track_id].mark_missed()
        
        # Remove deleted tracks
        tracks_to_delete = [
            tid for tid, track in self.tracks.items() 
            if track.state == 'deleted'
        ]
        for tid in tracks_to_delete:
            del self.tracks[tid]
        
        # Return confirmed tracks only
        confirmed_tracks = []
        for track_id, track in self.tracks.items():
            if track.state == 'confirmed':
                confirmed_tracks.append({
                    'track_id': track.track_id,
                    'bbox': track.bbox,
                    'name': track.name,
                    'confidence': track.confidence,
                    'embedding': track.embedding
                })
        
        return confirmed_tracks
    
    def get_all_tracks(self):
        """Get all active tracks (confirmed and tentative)"""
        all_tracks = []
        for track_id, track in self.tracks.items():
            if track.state != 'deleted':
                all_tracks.append({
                    'track_id': track.track_id,
                    'bbox': track.bbox,
                    'name': track.name,
                    'confidence': track.confidence,
                    'state': track.state,
                    'hits': track.hits
                })
        return all_tracks