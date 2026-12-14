import io
import copy
import time, datetime
from typing import List
from contextlib import redirect_stdout, nullcontext
from statistics import mean
from collections import defaultdict

import numpy as np
from tidecv import TIDE
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from boundary_iou.coco_instance_api.coco import COCO as COCO_b
from boundary_iou.coco_instance_api.cocoeval import COCOeval as COCOeval_b
from faster_coco_eval import COCOeval_faster as COCOeval_f
from tabulate import tabulate

from mmengine.fileio import load
from mmengine.logging import MMLogger

from robdet.evaluation.tide import TIDE_COCO, TIDE_COCOResult

# let's make life nice and colorful :)
class color:
   PURPLE = '\033[95m'
   CYAN = '\033[96m'
   DARKCYAN = '\033[36m'
   BLUE = '\033[94m'
   GREEN = '\033[92m'
   YELLOW = '\033[93m'
   RED = '\033[91m'
   BOLD = '\033[1m'
   UNDERLINE = '\033[4m'
   END = '\033[0m'

INFO = f"{color.YELLOW}{color.BOLD}INFO{color.END}"
INIT = f"{color.GREEN}{color.BOLD}INIT{color.END}"
DISABLE = f"{color.RED}{color.BOLD}DISABLE{color.END}"
WARNING = f"{color.RED}{color.BOLD}WARNING{color.END}"
UPDATE = f"{color.PURPLE}{color.BOLD}UPDATE{color.END}"
BUILD = f"{color.CYAN}{color.BOLD}BUILD{color.END}"
LOAD = f"{color.CYAN}{color.BOLD}LOAD{color.END}"
RUN = f"{color.PURPLE}{color.BOLD}RUN{color.END}"
RESULTS = f"{color.PURPLE}{color.BOLD}RESULTS{color.END}"


def coco_eval(data_name: str, eval_name: str, ann_file: str, results_file: str, iou_type: str,
              filter_imgIds: List[int] = None, use_faster_eval=True, verbose=False):

        assert iou_type in ['bbox', 'segm', 'boundary'], (
            f"Supported iou_type are ['bbox', 'segm', 'boundary'] "
            f"but got '{iou_type}'")

        with redirect_stdout(io.StringIO()) if not verbose else nullcontext():
            cocoGt = COCO_b(ann_file) if iou_type == 'boundary' else COCO(ann_file)

            predictions = load(results_file)
            if iou_type in ['segm', 'boundary']:
                # Refer to https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py#L331  # noqa
                # When evaluating mask AP, if the results contain bbox,
                # cocoapi will use the box area instead of the mask area
                # for calculating the instance area. Though the overall AP
                # is not affected, this leads to different
                # small/medium/large mask AP results.
                for x in predictions:
                    x.pop('bbox')

            # TODO: In faster eval, this is handled automatically, but not in the slow version, consider
            #       implementing this here!
            # for k,a in cocoGt.anns.items():
            #     if 'iscrowd' not in a:
            #         a['iscrowd'] = 0

            # NOTE: In some special cases, e.g. during development, the predictions might be empty because
            #       models will filter low ranking predictions. In these situations, cocoGt.loadRes([]) will
            #       raise an error. To avoid this, we add a dummy entry to the predictions which will always
            #       evaluate to 0 AP.
            if len(predictions) == 0:
                if verbose:
                    from mmengine.logging import MMLogger
                    logger: MMLogger = MMLogger.get_current_instance()
                    logger.warning((f"Empty predictions for {data_name} {eval_name} {iou_type}! "
                                    f"Adding dummy entry, all metrics will become 0!"))
                dummy = {'image_id': cocoGt.getImgIds()[0],  # a valid image id
                         'category_id': -1,
                         'score': 0.0,
                         'bbox': [0,0,0,0],
                         'segmentation': [],
                         'boundary': [] }
                predictions = [dummy]

            cocoDt = cocoGt.loadRes(predictions)

            if use_faster_eval:
                cocoEval = COCOeval_f(cocoGt, cocoDt, iou_type, print_function=print)
            else:
                if iou_type == 'boundary':
                    cocoDt.get_boundary = True  # boundaries have been added already
                    cocoEval = COCOeval_b(cocoGt, cocoDt, iou_type)
                else:
                    cocoEval = COCOeval(cocoGt, cocoDt, iou_type)

            # this is only used by nao to run nao-wo (without OOD images)
            if filter_imgIds is not None:
                cocoEval.params.imgIds = filter_imgIds
            cocoEval.evaluate()
            cocoEval.accumulate()
            if verbose:
                cocoEval.summarize()

        return (data_name, eval_name, iou_type, "AP", coco_summary(cocoEval))


def tide_eval(data_name, eval_name, ann_file: str, results_file: str, iou_type: str, 
              threshold: float, filter_imgIds = None, verbose=False):

    assert iou_type in ['bbox', 'segm', 'boundary'], (
        f"Supported iou_type are ['bbox', 'segm', 'boundary'] "
        f"but got '{iou_type}'")

    if verbose:
        tide_total = time.time()

    gt = TIDE_COCO(ann_file)

    predictions = load(results_file)
    if iou_type in ['segm', 'boundary']:
        # Refer to https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py#L331  # noqa
        # When evaluating mask AP, if the results contain bbox,
        # cocoapi will use the box area instead of the mask area
        # for calculating the instance area. Though the overall AP
        # is not affected, this leads to different
        # small/medium/large mask AP results.
        for x in predictions:
            x.pop('bbox')

    if filter_imgIds is not None:
        predictions = [r for r in predictions if r['image_id'] in filter_imgIds]

    dt = TIDE_COCOResult(predictions, iou_type)

    # NOTE: In this implementation, we assume that boundaries have been added to gt and dt already.
    #       If this is is not the case, the following would be necessary. Note further that we can
    #       only use cpus=1 if tide_eval is run in a worker process which is not allowed to spawn
    #       more processes on its own.
    #if iou_type == 'boundary':
        #gt.convert_to_boundary(cpus=1)
        #dt.convert_to_boundary(cpus=1)

    tide = TIDE()
    tide_modes = { 'bbox': TIDE.BOX, 'segm': TIDE.MASK, 'boundary': TIDE.BOUNDARY }

    run = tide.evaluate(gt=gt, preds=dt, mode=tide_modes[iou_type], pos_threshold=threshold, name=str(threshold), verbose=verbose)
    metrics = {}

    for error, value in run.fix_main_errors().items():
        metrics[error.short_name] = value

    for error, value in run.fix_special_errors().items():
        metrics[error.short_name] = value

    # add TIDE AP as sanity check, to be compared against AP from coco eval
    metrics['AP'] = run.ap

    if verbose:
        tide_total = time.time() - tide_total
        logger: MMLogger = MMLogger.get_current_instance()
        logger.info(f"tide_eval total time: {str(datetime.timedelta(seconds=int(tide_total)))}")

    return (data_name, eval_name, iou_type, "tide", { str(threshold).replace('.', '_'): metrics })


def _coco_summarize(params, eval, ap=1, iouThr=None, areaRng='all', maxDets=100, verbose=False):
    """
    Modified version of _summarize, instead of self.params and self.eval we pass these as arguments
    See: https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py#L427

    :param params: cocoEval.params
    :param eval: cocoEval.eval
    :param verbose: only print if requested
    :return: the requested statistic
    """

    p = params
    iStr = ' {:<18} {} @[ IoU={:<9} | area={:>6s} | maxDets={:>3d} ] = {:0.3f}'
    titleStr = 'Average Precision' if ap == 1 else 'Average Recall'
    typeStr = '(AP)' if ap == 1 else '(AR)'
    iouStr = '{:0.2f}:{:0.2f}'.format(p.iouThrs[0], p.iouThrs[-1]) \
        if iouThr is None else '{:0.2f}'.format(iouThr)

    aind = [i for i, aRng in enumerate(p.areaRngLbl) if aRng == areaRng]
    mind = [i for i, mDet in enumerate(p.maxDets) if mDet == maxDets]
    if ap == 1:
        # dimension of precision: [TxRxKxAxM]
        s = eval['precision']
        # IoU
        if iouThr is not None:
            t = np.where(iouThr == p.iouThrs)[0]
            s = s[t]
        s = s[:, :, :, aind, mind]
    else:
        # dimension of recall: [TxKxAxM]
        s = eval['recall']
        if iouThr is not None:
            t = np.where(iouThr == p.iouThrs)[0]
            s = s[t]
        s = s[:, :, aind, mind]
    if len(s[s > -1]) == 0:
        mean_s = -1
    else:
        mean_s = np.mean(s[s > -1])
    if verbose:
        print(iStr.format(titleStr, typeStr, iouStr, areaRng, maxDets, mean_s))
    return mean_s


def coco_summary(coco_eval: COCOeval, verbose=False):

    summary_dict = {}
    params, eval = coco_eval.params, coco_eval.eval

    # Add default COCO metrics (as in the standard 'summary')
    short_names = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl']
    stats = np.zeros((12,))
    stats[0] = _coco_summarize(params, eval, 1, verbose=verbose)
    stats[1] = _coco_summarize(params, eval, 1, iouThr=.5, maxDets=params.maxDets[2], verbose=verbose)
    stats[2] = _coco_summarize(params, eval, 1, iouThr=.75, maxDets=params.maxDets[2], verbose=verbose)
    stats[3] = _coco_summarize(params, eval, 1, areaRng='small', maxDets=params.maxDets[2], verbose=verbose)
    stats[4] = _coco_summarize(params, eval, 1, areaRng='medium', maxDets=params.maxDets[2], verbose=verbose)
    stats[5] = _coco_summarize(params, eval, 1, areaRng='large', maxDets=params.maxDets[2], verbose=verbose)
    stats[6] = _coco_summarize(params, eval, 0, maxDets=params.maxDets[0], verbose=verbose)
    stats[7] = _coco_summarize(params, eval, 0, maxDets=params.maxDets[1], verbose=verbose)
    stats[8] = _coco_summarize(params, eval, 0, maxDets=params.maxDets[2], verbose=verbose)
    stats[9] = _coco_summarize(params, eval, 0, areaRng='small', maxDets=params.maxDets[2], verbose=verbose)
    stats[10] = _coco_summarize(params, eval, 0, areaRng='medium', maxDets=params.maxDets[2], verbose=verbose)
    stats[11] = _coco_summarize(params, eval, 0, areaRng='large', maxDets=params.maxDets[2], verbose=verbose)
    summary_dict.update(dict([(name, stat) for name, stat in zip(short_names, stats)]))

    # Add detailed metrics
    #
    # Note that we use iouThr .8999999999999999 instead of 0.9 since _coco_summarize will filter with
    # np.where(iouThr == p.iouThrs) and p.iouThrs is set by cocoEval.params using the method
    # np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True) which, unfortunately,
    # does return 0.8999999999999999 instead of 0.9. Using 0.9 as filter for _coco_summarize will hence
    # cause an empty index array and will subsequently, report a score of -1.

    # Add the missing AP thresholds AP55-AP95 (for areaRng='all', maxDets=100)
    short_names = ['AP55', 'AP60', 'AP65', 'AP70', 'AP80', 'AP85', 'AP90', 'AP95']
    stats = np.zeros((8,))
    stats[0] = _coco_summarize(params, eval, 1, iouThr=.55, maxDets=params.maxDets[2], verbose=verbose)
    stats[1] = _coco_summarize(params, eval, 1, iouThr=.6,  maxDets=params.maxDets[2], verbose=verbose)
    stats[2] = _coco_summarize(params, eval, 1, iouThr=.65, maxDets=params.maxDets[2], verbose=verbose)
    stats[3] = _coco_summarize(params, eval, 1, iouThr=.7,  maxDets=params.maxDets[2], verbose=verbose)
    stats[4] = _coco_summarize(params, eval, 1, iouThr=.8,  maxDets=params.maxDets[2], verbose=verbose)
    stats[5] = _coco_summarize(params, eval, 1, iouThr=.85, maxDets=params.maxDets[2], verbose=verbose)
    stats[6] = _coco_summarize(params, eval, 1, iouThr=.8999999999999999, maxDets=params.maxDets[2], verbose=verbose)
    stats[7] = _coco_summarize(params, eval, 1, iouThr=.95, maxDets=params.maxDets[2], verbose=verbose)
    summary_dict.update(dict([(name, stat) for name, stat in zip(short_names, stats)]))

    # Add the AP thresholds AP50-AP95 (for areaRng='small'/'medium'/'large', maxDets=100)
    for abrev, areaRNG in [('s', 'small'),('m', 'medium'),('l', 'large')]:
        short_names = [f"{m}{abrev}" for m in ['AP50','AP55', 'AP60', 'AP65', 'AP70', 'AP75', 'AP80', 'AP85', 'AP90', 'AP95']]

        stats = np.zeros((10,))
        stats[0] = _coco_summarize(params, eval, 1, iouThr=.5,  areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[1] = _coco_summarize(params, eval, 1, iouThr=.55, areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[2] = _coco_summarize(params, eval, 1, iouThr=.6,  areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[3] = _coco_summarize(params, eval, 1, iouThr=.65, areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[4] = _coco_summarize(params, eval, 1, iouThr=.7,  areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[5] = _coco_summarize(params, eval, 1, iouThr=.75, areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[6] = _coco_summarize(params, eval, 1, iouThr=.8,  areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[7] = _coco_summarize(params, eval, 1, iouThr=.85, areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        stats[8] = _coco_summarize(params, eval, 1, iouThr=.8999999999999999, areaRng=areaRNG, maxDets=params.maxDets[2],
                                    verbose=verbose)
        stats[9] = _coco_summarize(params, eval, 1, iouThr=.95, areaRng=areaRNG, maxDets=params.maxDets[2], verbose=verbose)
        summary_dict.update(dict([(name, stat) for name, stat in zip(short_names, stats)]))

    return summary_dict


def tide_summary(tide_dict: dict):
    # tide_dict = { 0.5: { e1 :v1, e2: v2, ...}, 0.55: {}, ... }

    # first, let's sort the numerical keys (order can be arbitrary due to multiprocessing earlier)
    tide_dict = dict(sorted(tide_dict.items()))

    # add mean over all thresholds
    avg = {}
    for threshold, metrics in tide_dict.items():
        for error, value in metrics.items():
            error_list = avg.setdefault(error, [])
            error_list.append(value)
    for error, values in avg.items():
        avg[error] = np.mean(values)
    tide_dict['mean'] = avg

    # add relative metrics for every entry (only for the default error types)
    for threshold, metrics in tide_dict.items():
        ignore = (metrics['AP'] + metrics['FalsePos'] + metrics['FalseNeg'])
        total_error = sum(metrics.values()) - ignore
        relative_errors = {}
        for error, value in metrics.items():
            if error in ['AP', 'FalsePos', 'FalseNeg']: continue
            relative_errors[f"r{error}"] = (value / total_error) if total_error > 0.0 else 0.0
        metrics.update(relative_errors)

    return tide_dict


def coco_o_summary(metrics: dict, ms_coco_ap: float):
    # metrics must be { 'coco-o' : { v: { v: metrics } for v in coco-o versions }}
    # as returned by CocoMetric_RDB.evaluate('coco-o')

    # first, unwrap the unnecessary nesting
    metrics = { v: m[v] for v, m in metrics['coco-o'].items() }

    # second, calculate avg over all versions
    avg_dict = { 'bbox': {} }
    for v, m in metrics.items():
        for m_name, m_value in m['bbox'].items():  # coco-o only has bbox
            if m_name == 'tide':
                m_tide = avg_dict['bbox'].setdefault('tide', {})
                m_tide = m_tide.setdefault('mean', {})
                for t_name, t_value in m_value['mean'].items():
                    if t_name.startswith('r'): continue  # skip relative errors
                    t_list = m_tide.setdefault(t_name, [])
                    t_list.append(t_value)
            else:
                m_list = avg_dict['bbox'].setdefault(m_name, [])
                m_list.append(m_value)

    for m_name, m_list in avg_dict['bbox'].items():
        if m_name == 'tide':
            tide_dict = avg_dict['bbox']['tide']['mean']
            for t_name, t_list in m_list['mean'].items():
                tide_dict[t_name] = np.mean(t_list)
            # new relative errors
            ignore = (tide_dict['AP'] + tide_dict['FalsePos'] + tide_dict['FalseNeg'])
            total_error = sum(tide_dict.values()) - ignore
            re = {}
            for error, value in tide_dict.items():
                if error in ['AP', 'FalsePos', 'FalseNeg']: continue
                re[f"r{error}"] = (value / total_error) if total_error > 0.0 else 0.0
            tide_dict.update(re)
            avg_dict['bbox'][m_name]['mean'] = tide_dict
        else:
            avg_dict['bbox'][m_name] = np.mean(m_list)
    metrics['avg'] = avg_dict

    # third, add ER metric as defined in: https://arxiv.org/abs/2307.12730
    # ER(f) = mAP_ood(f) − 0.45 × mAP_id(f) where
    # mAP_ood is the avg AP over all coco-o versions and
    # mAP_id is the AP on ms-coco
    # NOTE: the paper reports APs in (0,100), we use (0,1) so
    #       we do ER*100 to compare to the paper more easily!
    metrics['ER'] = (metrics['avg']['bbox']['AP'] - 0.45 * ms_coco_ap) * 100

    return {'coco-o': metrics}


def coco_c_summary(metrics: dict, prev_metrics: dict):

    # prepare the clean values so we can calculate rPC later
    Pclean = {}
    for d in [n for n in ['ms-coco', 'sama-coco', 'coco-rem'] if n in prev_metrics.keys()]:
        Pclean[d] = prev_metrics[d]

    # get some keys in advance so we can loop more easily (still ugly, sry)
    corruptions = list(metrics.keys())
    severities = list(metrics[corruptions[0]].keys())
    datasets = list(metrics[corruptions[0]][severities[0]].keys())
    for d in datasets:
        assert d in Pclean.keys(), f"metrics and prev_metrics have different datasets! {datasets} vs. {Pclean.keys()}"
    iou_types = list(metrics[corruptions[0]][severities[0]][datasets[0]].keys())
    metric_keys = list(metrics[corruptions[0]][severities[0]][datasets[0]]['bbox'].keys())
    if 'tide' in metric_keys:
        tide_keys = list(metrics[corruptions[0]][severities[0]][datasets[0]]['bbox']['tide']['mean'].keys())
    else:
        tide_keys = []

    # add an avg per corruption type
    for c in corruptions:
        avg = {}
        for d in datasets:
            avg[d] = {}
            for i in iou_types:
                avg[d][i] = {}
                for m in metric_keys:
                    if m == 'tide':
                        tide_avg = {}
                        tide_avg = tide_avg.setdefault('mean', {})
                        for t in tide_keys:
                            if t.startswith('r'): continue  # skip relative errors
                            tide_avg[t] = np.mean([metrics[c][s][d][i][m]['mean'][t] for s in severities])
                        # new relative errors
                        ignore = (tide_avg['AP'] + tide_avg['FalsePos'] + tide_avg['FalseNeg'])
                        total_error = sum(tide_avg.values()) - ignore
                        re = {}
                        for error, value in tide_avg.items():
                            if error in ['AP', 'FalsePos', 'FalseNeg']: continue
                            re[f"r{error}"] = (value / total_error) if total_error > 0.0 else 0.0
                        tide_avg.update(re)
                        avg[d][i][m] = {}
                        avg[d][i][m]['mean'] = tide_avg
                    else:
                        avg[d][i][m] = np.mean([metrics[c][s][d][i][m] for s in severities])
        metrics[c]['avg'] = avg

    # add mPC and rPC
    mPC, rPC = {}, {}
    for d in datasets:
        mPC[d], rPC[d] = {}, {}
        for i in iou_types:
            mPC[d][i], rPC[d][i] = {}, {}
            for m in metric_keys:
                if m == 'tide':
                    tide_mPC = {}
                    tide_mPC = tide_mPC.setdefault('mean', {})
                    for t in tide_keys:
                        if t.startswith('r'): continue  # skip relative errors
                        tide_mPC[t] = np.mean([metrics[c]['avg'][d][i][m]['mean'][t] for c in corruptions])
                    # new relative errors
                    ignore = (tide_mPC['AP'] + tide_mPC['FalsePos'] + tide_mPC['FalseNeg'])
                    total_error = sum(tide_mPC.values()) - ignore
                    re = {}
                    for error, value in tide_mPC.items():
                        if error in ['AP', 'FalsePos', 'FalseNeg']: continue
                        re[f"r{error}"] = (value / total_error) if total_error > 0.0 else 0.0
                    tide_mPC.update(re)
                    mPC[d][i][m] = {}
                    mPC[d][i][m]['mean'] = tide_mPC
                else:
                    mPC[d][i][m] = np.mean([metrics[c]['avg'][d][i][m] for c in corruptions])
                    rPC[d][i][m] = (mPC[d][i][m] / Pclean[d][i][m]) if Pclean[d][i][m] > 0.0 else 0.0
    metrics['mPC'] = mPC
    metrics['rPC'] = rPC

    return {'coco-c': metrics}


def ocs_coco_summary(metrics: dict, prev_metrics: dict):

    # prepare the clean values so we can calculate rPC later
    Pclean = {}
    for d in [n for n in ['ms-coco'] if n in prev_metrics.keys()]:
        Pclean[d] = prev_metrics[d]

    # get some keys in advance so we can loop more easily (still ugly, sry)
    versions = list(metrics.keys())
    blend_spaces = list(metrics[versions[0]].keys())
    # alpha '0.1' is present in both blend_spaces
    datasets = list(metrics[versions[0]][blend_spaces[0]]['0_1'].keys())
    for d in datasets:
        assert d in Pclean.keys(), f"metrics and prev_metrics have different datasets! {datasets} vs. {Pclean.keys()}"
    iou_types = list(metrics[versions[0]][blend_spaces[0]]['0_1'][datasets[0]].keys())
    metric_keys = list(metrics[versions[0]][blend_spaces[0]]['0_1'][datasets[0]]['bbox'].keys())
    if 'tide' in metric_keys:
        tide_keys = list(metrics[versions[0]][blend_spaces[0]]['0_1'][datasets[0]]['bbox']['tide']['mean'].keys())
    else:
        tide_keys = []

    # add mPC and rPC per version and blend space
    for v in versions:
        for b in blend_spaces:
            if b == 'pixel_space':  # this requires to source 0.0 from coco and 1.0 from feature space
                raise NotImplementedError()
            mPC, rPC = {}, {}
            alphas = metrics[v][b].keys()
            for d in datasets:
                mPC[d], rPC[d] = {}, {}
                for i in iou_types:
                    mPC[d][i], rPC[d][i] = {}, {}
                    for m in metric_keys:
                        if m == 'tide':
                            tide_mPC = {}
                            tide_mPC = tide_mPC.setdefault('mean', {})
                            for t in tide_keys:
                                if t.startswith('r'): continue  # skip relative errors
                                tide_mPC[t] = np.mean([metrics[v][b][a][d][i][m]['mean'][t] for a in alphas])
                            # new relative errors
                            ignore = (tide_mPC['AP'] + tide_mPC['FalsePos'] + tide_mPC['FalseNeg'])
                            total_error = sum(tide_mPC.values()) - ignore
                            re = {}
                            for error, value in tide_mPC.items():
                                if error in ['AP', 'FalsePos', 'FalseNeg']: continue
                                re[f"r{error}"] = (value / total_error) if total_error > 0.0 else 0.0
                            tide_mPC.update(re)
                            mPC[d][i][m] = {}
                            mPC[d][i][m]['mean'] = tide_mPC
                        else:
                            mPC[d][i][m] = np.mean([metrics[v][b][a][d][i][m] for a in alphas])
                            rPC[d][i][m] = (mPC[d][i][m] / Pclean[d][i][m]) if Pclean[d][i][m] > 0.0 else 0.0
            metrics[v][b]['mPC'] = mPC
            metrics[v][b]['rPC'] = rPC

    return {'ocs-coco': metrics}


# helper to reduce multiple evals
def _collect_as_flat_keys(d, path=(), acc=None):
    if acc is None:
        acc = defaultdict(list)

    for k, v in d.items():
        if isinstance(v, dict):
            _collect_as_flat_keys(v, path + (k,), acc)
        else:
            acc[path + (k,)].append(v)
    return acc

# helper to reduce multiple evals
def _reduce_mean(acc):
    result = {}
    for keys, values in acc.items():
        d = result
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = mean(values)
    return result

# helper to reduce multiple evals
def accumulate_means(splits_list):

    acc_values = defaultdict(list)
    for s_dict in splits_list:
        _collect_as_flat_keys(s_dict, acc=acc_values)

    return _reduce_mean(acc_values)


def print_summaries(metrics_dict: dict, split: str, return_str=False):

    metrics_dict = copy.deepcopy(metrics_dict[split])
    if 'runtimes' in split:
        metrics_dict = {'runtimes' : metrics_dict }
        split_info = ""
    else:
        split_info = f"{split}."

    # TODO: put a description of the dict structure somewhere (per dataset)

    c_headers = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl']
    t_headers = ['AP', 'Cls', 'Loc', 'Both', 'Dupe', 'Bkg', 'Miss', 'FalsePos', 'FalseNeg',
                    'rCls', 'rLoc', 'rBoth', 'rDupe', 'rBkg', 'rMiss', 'rCheck']

    #_diff_tide_pycocotools(metrics_dict)  # DEBUG tide vs pycocotools

    log_str = ""

    #for dataset, values in metrics_dict.items():
    # define the order of the datasets here
    for dataset in ['ms-coco', 'sama-coco', 'coco-rem', 'nao', 'nao-wo', 'coco-o', 'coco-c', 'ocs-coco', 'runtimes']:
        if dataset not in metrics_dict.keys():
            continue
        values = metrics_dict[dataset]
        #print(f"\n{RESULTS} {split_info}{dataset}:")
        log_str += f"\n\n{RESULTS} {split_info}{dataset}:"

        if dataset in ['ms-coco', 'sama-coco', 'coco-rem', 'nao', 'nao-wo', 'coco-nut']:
            c_table = []
            t_table = []
            for iou_type, metrics in values.items():
                c_table.append([iou_type, *[np.round(metrics[m]*100, decimals=2) for m in c_headers]])
                if 'tide' in metrics.keys():
                    t_metrics = metrics['tide']['mean']
                    checksum = sum([m for e, m in t_metrics.items() if str(e).startswith('r')])
                    row = [
                        iou_type,
                        *[np.round(t_metrics[m], decimals=2) for m in t_headers[:-1]],
                        np.round(checksum, decimals=2)
                    ]
                    t_table.append(row)
            #print(tabulate(c_table, c_headers, tablefmt="github"), f'\n')
            log_str += (f'\n' + tabulate(c_table, c_headers, tablefmt="github") + f'\n')
            if t_table:
                #print(tabulate(t_table, ['TIDE', *t_headers], tablefmt="github"))
                log_str += (f'\n' + tabulate(t_table, ['TIDE', *t_headers], tablefmt="github"))

        if dataset == 'coco-o':
            o_headers = ['ms-coco', 'sketch', 'weather', 'cartoon',
                            'painting', 'tattoo', 'handmake', 'avg', 'ER']

            # the coco-o metric as shown in the paper
            o_table = [
                metrics_dict['ms-coco']['bbox']['AP']*100,
                *[values[v]['bbox']['AP']*100 for v in o_headers[1:-1]],
                values['ER']
            ]
            o_table = [['bbox', *[np.round(m, decimals=2) for m in o_table]]]

            # detailed metrics per dataset version (there is only iou_type 'bbox')
            c_table = []
            t_table = []
            for version in o_headers[1:-1]:
                metrics = values[version]['bbox']
                c_table.append([version, *[np.round(metrics[m]*100, decimals=2) for m in c_headers]])
                if 'tide' in metrics.keys():
                    t_metrics = metrics['tide']['mean']
                    checksum = sum([m for e, m in t_metrics.items() if str(e).startswith('r')])
                    row = [
                        version,
                        *[np.round(t_metrics[m], decimals=2) for m in t_headers[:-1]],
                        np.round(checksum, decimals=2)
                    ]
                    t_table.append(row)

            #print(tabulate(o_table, o_headers, tablefmt="github"), f'\n')
            log_str += (f'\n' + tabulate(o_table, o_headers, tablefmt="github") + f'\n')
            #print(tabulate(c_table, c_headers, tablefmt="github"), f'\n')
            log_str += (f'\n' + tabulate(c_table, c_headers, tablefmt="github") + f'\n')
            if t_table:
                #print(tabulate(t_table, ['TIDE', *t_headers], tablefmt="github"))
                log_str += (f'\n' + tabulate(t_table, ['TIDE', *t_headers], tablefmt="github"))

        if dataset == 'coco-c':
            cc_headers = ['Pclean', 'mPC', 'rPC',
                            'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur',
                            'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog', 'brightness', 'contrast',
                            'elastic_transform', 'pixelate', 'jpeg_compression']

            e_datasets = list(values['mPC'].keys())
            iou_types = list(values['mPC'][e_datasets[0]].keys())
            # the coco-c metrics as in the paper, including per corruption mean mAPs
            for d in e_datasets:
                cc_table = []
                for iou_type in iou_types:
                    row = [
                        metrics_dict[d][iou_type]['AP']*100,  # Pclean
                        values['mPC'][d][iou_type]['AP']*100, # mPC
                        values['rPC'][d][iou_type]['AP']*100, # rPC
                        *[values[c]['avg'][d][iou_type]['AP']*100 for c in cc_headers[3:]]
                    ]
                    row = [np.round(r, decimals=2) for r in row]
                    row = [iou_type, *row]
                    cc_table.append(row)
                #print(tabulate(cc_table, [d, *cc_headers], tablefmt="github"), f'\n')
                log_str += (f'\n' + tabulate(cc_table, [d, *cc_headers], tablefmt="github") + f'\n')
            # keep datasets together and print tide here, improves readability
            for d in e_datasets:
                ct_table = []
                for iou_type in iou_types:
                    if 'tide' in values['mPC'][d][iou_type].keys():
                        t_metrics = values['mPC'][d][iou_type]['tide']['mean']
                        checksum = sum([m for e, m in t_metrics.items() if str(e).startswith('r')])
                        row = [
                            iou_type,
                            *[np.round(t_metrics[m], decimals=2) for m in t_headers[:-1]],
                            np.round(checksum, decimals=2)
                        ]
                        ct_table.append(row)
                if ct_table:
                    #print(tabulate(ct_table, [f'TIDE (mPC {d})', *t_headers], tablefmt="github"), f'\n')
                    log_str += (f'\n' + tabulate(ct_table, [f'TIDE (mPC {d})', *t_headers], tablefmt="github") + f'\n')

        if dataset == 'ocs-coco':

            e_blend_space = list(values['stylized_coco'].keys())
            e_datasets = list(values['stylized_coco'][e_blend_space[0]]['mPC'].keys())
            iou_types = list(values['stylized_coco'][e_blend_space[0]]['mPC'][e_datasets[0]].keys())
            short_names_v = {
                                'stylized_coco': 'Stylized',
                                'stylized_coco_objects': 'Objects',
                                'stylized_coco_background': 'Background'
                            }
            for d in e_datasets:
                for b in e_blend_space:
                    cc_headers = [f"{d} ({b})", 'Pclean', 'Stylized (rPC)', 'Objects (rPC)', 'Background (rPC)', 'Stylized (mPC)', 'Objects (mPC)', 'Background (mPC)']
                    cc_table = []
                    for iou_type in iou_types:
                        row = [
                            metrics_dict[d][iou_type]['AP']*100,  # Pclean
                            values['stylized_coco'][b]['rPC'][d][iou_type]['AP']*100, # rPC
                            values['stylized_coco_objects'][b]['rPC'][d][iou_type]['AP']*100, # rPC
                            values['stylized_coco_background'][b]['rPC'][d][iou_type]['AP']*100, # rPC
                            values['stylized_coco'][b]['mPC'][d][iou_type]['AP']*100, # mPC
                            values['stylized_coco_objects'][b]['mPC'][d][iou_type]['AP']*100, # mPC
                            values['stylized_coco_background'][b]['mPC'][d][iou_type]['AP']*100, # mPC
                        ]
                        row = [np.round(r, decimals=2) for r in row]
                        row = [iou_type, *row]
                        cc_table.append(row)
                    #print(tabulate(cc_table, [d, *cc_headers], tablefmt="github"), f'\n')
                    log_str += (f'\n' + tabulate(cc_table, cc_headers, tablefmt="github") + f'\n')

                    for v in ['stylized_coco', 'stylized_coco_objects', 'stylized_coco_background']:
                        ct_table = []
                        for iou_type in iou_types:
                            #if 'tide' in values['mPC'][d][iou_type].keys():
                            #    t_metrics = values['mPC'][d][iou_type]['tide']['mean']
                            if 'tide' in values[v][b]['mPC'][d][iou_type].keys():
                                t_metrics = values[v][b]['mPC'][d][iou_type]['tide']['mean']
                                checksum = sum([m for e, m in t_metrics.items() if str(e).startswith('r')])
                                row = [
                                    iou_type,
                                    *[np.round(t_metrics[m], decimals=2) for m in t_headers[:-1]],
                                    np.round(checksum, decimals=2)
                                ]
                                ct_table.append(row)
                        if ct_table:
                            #print(tabulate(ct_table, [f'TIDE (mPC {d})', *t_headers], tablefmt="github"), f'\n')
                            log_str += (f'\n' + tabulate(ct_table, [f'TIDE {short_names_v[v]} (mPC)', *t_headers], tablefmt="github") + f'\n')

        if dataset == 'runtimes':
            r_headers = ['dataset', 'results (sec.)', 'metrics (sec.)', 'total (sec.)']
            r_table = []
            for d, t in values.items():
                if d == 'epoch': continue  # put epoch total last
                r_table.append([d, f"{t['results']:.1f}", f"{t['metrics']:.1f}", f"{t['total']:.1f}"])
                if d == 'coco-c':
                    for c in ['gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur', 'glass_blur',
                              'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog', 'brightness', 'contrast',
                              'elastic_transform', 'pixelate', 'jpeg_compression']:
                        if c in t.keys():
                            r_table.append([f"{d}.{c}", f"{t[c]['results']:.1f}", f"{t[c]['metrics']:.1f}", f"{t[c]['total']:.1f}"])

            # put epoch total last
            if 'epoch' in values.keys():
                d = 'epoch'
                t = values[d]
                r_table.append([d, f"{t['results']:.1f}", f"{t['metrics']:.1f}", f"{t['total']:.1f}"])

            #print(tabulate(r_table, r_headers, tablefmt="github"), f'\n')
            log_str += (f'\n' + tabulate(r_table, r_headers, tablefmt="github") + f'\n')

    if return_str:
        return log_str
    else:
        print(log_str)
