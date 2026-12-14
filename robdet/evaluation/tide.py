# Source: https://github.com/dbolya/tide/blob/master/tidecv/datasets.py
# Original License: MIT (https://github.com/dbolya/tide/blob/master/LICENSE)
# Modified for robdet (ported by Johannes Theodoridis): Adapted TIDE COCO/COCOResult loaders to accept pre-loaded dicts and box-only datasets without masks.
import json

from tidecv import functions as f
from tidecv.data import Data


def TIDE_COCO(annotations: str | dict, name:str=None) -> Data:
    """
    Loads ground truth from a COCO-style annotation file or dict.

    NOTE: copy of tide COCO: accepts already loaded annotation dicts (in addition to file name)
          also checks if ann has segmentation to allow datasets without masks, e.g. coco-c, nao, ...
    """
    if isinstance(annotations, str):  # i.e. annotation_file
        with open(annotations, 'r') as json_file:
            cocojson = json.load(json_file)
    else:
        cocojson = annotations
    if name is None: name = cocojson['info']['description']

    images = cocojson['images']
    anns   = cocojson['annotations']
    cats   = cocojson['categories'] if 'categories' in cocojson else None

    # Add everything from the coco json into our data structure
    data = Data(name, max_dets=100)

    image_lookup = {}

    for idx, image in enumerate(images):
        image_lookup[image['id']] = image
        data.add_image(image['id'], image['file_name'])

    if cats is not None:
        for cat in cats:
            data.add_class(cat['id'], cat['name'])

    for ann in anns:
        image  = ann['image_id']
        _class = ann['category_id']
        box    = ann['bbox']
        if ann['segmentation']:
            mask = f.toRLE(ann['segmentation'], image_lookup[image]['width'], image_lookup[image]['height'])
        else:
            mask = None
        boundary = ann['boundary'] if 'boundary' in ann.keys() else None  # we assume boundaries are RLEs when given

        if ann.get('iscrowd', False):  # COCO crowds are ignored (somme ann files have 'iscrowd' not set)
            data.add_ignore_region(image, _class, box, mask, boundary)
        else:
            data.add_ground_truth(image, _class, box, mask, boundary)

    return data


def TIDE_COCOResult(results: str | list, name) -> Data:
        """
        Loads predictions from a COCO-style results file or list

        NOTE: copy of tide COCOResult: accepts already loaded results dicts (in addition to file name)
        """
        if isinstance(results, str):
            with open(results, 'r') as json_file:
                results = json.load(json_file)

        data = Data(name)
        for det in results:
            image = det['image_id']
            _cls  = det['category_id']
            score = det['score']
            box   = det['bbox']         if 'bbox'         in det else None
            mask  = det['segmentation'] if 'segmentation' in det else None
            boundary = det['boundary']  if 'boundary'     in det else None

            data.add_detection(image, _cls, score, box, mask, boundary)
        return data
