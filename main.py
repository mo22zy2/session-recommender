#!/usr/bin/env python36
# -*- coding: utf-8 -*-


######################################################
# Adapted from CRIPAC-DIG/SR-GNN for fair comparison #
######################################################

import argparse
import pickle
import time
import torch
from utils import  Data, split_validation
from model import *

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='sample', help='dataset name: diginetica/yoochoose1_64')
parser.add_argument('--batchSize', type=int, default=100, help='input batch size')
parser.add_argument('--hiddenSize', type=int, default=96, help='hidden state size')
parser.add_argument('--nhead', type=int, default=2, help='the number of heads of multi-head attention')
parser.add_argument('--layer', type=int, default=1, help='number of SAN layers')
parser.add_argument('--feedforward', type=int, default=4, help='the multipler of hidden state size')
parser.add_argument('--epoch', type=int, default=12, help='the number of epochs to train for')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')  # [0.001, 0.0005, 0.0001]
parser.add_argument('--lr_dc', type=float, default=0.1, help='learning rate decay rate')
parser.add_argument('--lr_dc_step', type=int, default=3, help='the number of steps after which the learning rate decay')
parser.add_argument('--l2', type=float, default=1e-5, help='l2 penalty')  # [0.001, 0.0005, 0.0001, 0.00005, 0.00001]
parser.add_argument('--patience', type=int, default=10, help='the number of epoch to wait before early stop ')
parser.add_argument('--validation', action='store_true', help='validation')
parser.add_argument('--valid_portion', type=float, default=0.1, help='split the portion of training set as validation set')
parser.add_argument('--export', default='', help='path to save the top-20 test predictions (pickle)')
parser.add_argument('--checkpoint', default='', help='path to save the resumable model checkpoint (overwritten every epoch)')
parser.add_argument('--resume', default='', help='checkpoint to continue training from')
parser.add_argument('--start-epoch', type=int, default=None, help='epoch offset used to restore the learning-rate schedule on resume')
opt = parser.parse_args()
print(opt)


def main():
    train_data = pickle.load(open('./datasets/' + opt.dataset + '/train.txt', 'rb'))
    if opt.validation:
        train_data, valid_data = split_validation(train_data, opt.valid_portion)
        test_data = valid_data
    else:
        test_data = pickle.load(open('./datasets/' + opt.dataset + '/test.txt', 'rb'))

    # derive the catalogue size from the data instead of hardcoding it per dataset
    all_seqs = list(train_data[0]) + list(test_data[0])
    n_node = max((max(s) for s in all_seqs if len(s) > 0), default=0) + 1
    print('n_node:', n_node)

    train_data = Data(train_data, shuffle=True)
    test_data = Data(test_data, shuffle=False)


    model = trans_to_cuda(SelfAttentionNetwork(opt, n_node))

    if opt.resume:
        ckpt = torch.load(opt.resume, map_location='cuda' if torch.cuda.is_available() else 'cpu')
        if isinstance(ckpt, dict) and 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
            if 'optimizer' in ckpt:
                model.optimizer.load_state_dict(ckpt['optimizer'])
            if opt.start_epoch is None and 'epoch' in ckpt:
                opt.start_epoch = int(ckpt['epoch']) + 1
            print('resumed from %s (last epoch %d)' % (opt.resume, opt.start_epoch - 1))
        else:
            model.load_state_dict(ckpt)
            print('resumed weights from %s (no optimizer state)' % opt.resume)
    first_epoch = opt.start_epoch or 0
    for _ in range(first_epoch):  # keep the learning-rate schedule continuous
        model.scheduler.step()
    print('starting at epoch %d | lr %.2e' % (first_epoch, model.optimizer.param_groups[0]['lr']))

    start = time.time()
    best_result = [0, 0]
    best_epoch = [0, 0]
    best_state = None
    bad_counter = 0
    for epoch in range(first_epoch, first_epoch + opt.epoch):
        print('-------------------------------------------------------')
        print('epoch: ', epoch)
        hit, mrr = train_test(model, train_data, test_data)
        flag = 0
        if hit >= best_result[0]:
            best_result[0] = hit
            best_epoch[0] = epoch
            flag = 1
        if mrr >= best_result[1]:
            best_result[1] = mrr
            best_epoch[1] = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            flag = 1
        print('Best Result:')
        print('\tRecall@20:\t%.4f\tMMR@20:\t%.4f\tEpoch:\t%d,\t%d'% (best_result[0], best_result[1], best_epoch[0], best_epoch[1]))
        if opt.checkpoint:
            torch.save({'model': model.state_dict(),
                        'optimizer': model.optimizer.state_dict(),
                        'epoch': epoch}, opt.checkpoint)
        bad_counter += 1 - flag
        if bad_counter >= opt.patience:
            break
    print('-------------------------------------------------------')
    if best_state is not None:
        model.load_state_dict(best_state)
    if opt.export:
        targets, tops = predict_top20(model, test_data)
        with open(opt.export, 'wb') as f:
            pickle.dump({'per_sample': {'targets': targets, 'top20': tops}}, f)
        print('exported %d test predictions -> %s' % (len(targets), opt.export))
    end = time.time()
    print("Run time: %f s" % (end - start))


def predict_top20(model, test_data):
    model.eval()
    targets_all, tops = [], []
    for i in test_data.generate_batch(model.batch_size):
        targets, scores = forward(model, i, test_data)
        sub_scores = scores.topk(20)[1]
        sub_scores = trans_to_cpu(sub_scores).detach().numpy()
        targets_all += list(targets)
        tops += [[int(x) for x in row] for row in sub_scores]
    return targets_all, tops


if __name__ == '__main__':
    main()