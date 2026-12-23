---
layout: docs
title: "AI: Deep Learning Architectures"
description: "The main neural-network families, from the multilayer perceptron to Transformers and state-space models: what each one assumes about its data, what it computes, and what it costs."
permalink: /docs/technology/ai/deep-learning-architectures.html
---

A neural-network architecture is a decision about which inputs each output may look at, and which of those connections share a weight. Everything else (depth, width, normalization, residual connections) is largely common to all of them. After this page you should be able to look at a kind of data and say which architecture fits it, why, and what it will cost to run.

[Deep Learning Theory](deep-learning-theory.html) covers why such networks can be trained at all.

## Overview

<figure class="fig fig--wide">
<svg viewBox="0 0 720 240" role="img" aria-label="Which inputs each output reads under four kinds of layer">
<text x="98.5" y="24" class="th" text-anchor="middle">Dense</text>
<rect class="f1" x="22" y="40" width="15.5" height="15.5" fill-opacity="0.33"/>
<rect class="f1" x="39" y="40" width="15.5" height="15.5" fill-opacity="0.60"/>
<rect class="f1" x="56" y="40" width="15.5" height="15.5" fill-opacity="0.45"/>
<rect class="f1" x="73" y="40" width="15.5" height="15.5" fill-opacity="0.65"/>
<rect class="f1" x="90" y="40" width="15.5" height="15.5" fill-opacity="0.67"/>
<rect class="f1" x="107" y="40" width="15.5" height="15.5" fill-opacity="0.18"/>
<rect class="f1" x="124" y="40" width="15.5" height="15.5" fill-opacity="0.13"/>
<rect class="f1" x="141" y="40" width="15.5" height="15.5" fill-opacity="0.86"/>
<rect class="f1" x="158" y="40" width="15.5" height="15.5" fill-opacity="0.35"/>
<rect class="f1" x="22" y="57" width="15.5" height="15.5" fill-opacity="0.33"/>
<rect class="f1" x="39" y="57" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="56" y="57" width="15.5" height="15.5" fill-opacity="0.53"/>
<rect class="f1" x="73" y="57" width="15.5" height="15.5" fill-opacity="0.86"/>
<rect class="f1" x="90" y="57" width="15.5" height="15.5" fill-opacity="0.54"/>
<rect class="f1" x="107" y="57" width="15.5" height="15.5" fill-opacity="0.68"/>
<rect class="f1" x="124" y="57" width="15.5" height="15.5" fill-opacity="0.25"/>
<rect class="f1" x="141" y="57" width="15.5" height="15.5" fill-opacity="0.68"/>
<rect class="f1" x="158" y="57" width="15.5" height="15.5" fill-opacity="0.88"/>
<rect class="f1" x="22" y="74" width="15.5" height="15.5" fill-opacity="0.58"/>
<rect class="f1" x="39" y="74" width="15.5" height="15.5" fill-opacity="0.77"/>
<rect class="f1" x="56" y="74" width="15.5" height="15.5" fill-opacity="0.71"/>
<rect class="f1" x="73" y="74" width="15.5" height="15.5" fill-opacity="0.18"/>
<rect class="f1" x="90" y="74" width="15.5" height="15.5" fill-opacity="0.79"/>
<rect class="f1" x="107" y="74" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="124" y="74" width="15.5" height="15.5" fill-opacity="0.39"/>
<rect class="f1" x="141" y="74" width="15.5" height="15.5" fill-opacity="0.15"/>
<rect class="f1" x="158" y="74" width="15.5" height="15.5" fill-opacity="0.88"/>
<rect class="f1" x="22" y="91" width="15.5" height="15.5" fill-opacity="0.54"/>
<rect class="f1" x="39" y="91" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f1" x="56" y="91" width="15.5" height="15.5" fill-opacity="0.89"/>
<rect class="f1" x="73" y="91" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f1" x="90" y="91" width="15.5" height="15.5" fill-opacity="0.93"/>
<rect class="f1" x="107" y="91" width="15.5" height="15.5" fill-opacity="0.47"/>
<rect class="f1" x="124" y="91" width="15.5" height="15.5" fill-opacity="0.82"/>
<rect class="f1" x="141" y="91" width="15.5" height="15.5" fill-opacity="0.51"/>
<rect class="f1" x="158" y="91" width="15.5" height="15.5" fill-opacity="0.94"/>
<rect class="f1" x="22" y="108" width="15.5" height="15.5" fill-opacity="0.89"/>
<rect class="f1" x="39" y="108" width="15.5" height="15.5" fill-opacity="0.21"/>
<rect class="f1" x="56" y="108" width="15.5" height="15.5" fill-opacity="0.24"/>
<rect class="f1" x="73" y="108" width="15.5" height="15.5" fill-opacity="0.31"/>
<rect class="f1" x="90" y="108" width="15.5" height="15.5" fill-opacity="0.97"/>
<rect class="f1" x="107" y="108" width="15.5" height="15.5" fill-opacity="0.50"/>
<rect class="f1" x="124" y="108" width="15.5" height="15.5" fill-opacity="0.67"/>
<rect class="f1" x="141" y="108" width="15.5" height="15.5" fill-opacity="0.38"/>
<rect class="f1" x="158" y="108" width="15.5" height="15.5" fill-opacity="0.57"/>
<rect class="f1" x="22" y="125" width="15.5" height="15.5" fill-opacity="0.46"/>
<rect class="f1" x="39" y="125" width="15.5" height="15.5" fill-opacity="0.43"/>
<rect class="f1" x="56" y="125" width="15.5" height="15.5" fill-opacity="0.63"/>
<rect class="f1" x="73" y="125" width="15.5" height="15.5" fill-opacity="0.63"/>
<rect class="f1" x="90" y="125" width="15.5" height="15.5" fill-opacity="0.92"/>
<rect class="f1" x="107" y="125" width="15.5" height="15.5" fill-opacity="0.72"/>
<rect class="f1" x="124" y="125" width="15.5" height="15.5" fill-opacity="0.94"/>
<rect class="f1" x="141" y="125" width="15.5" height="15.5" fill-opacity="0.87"/>
<rect class="f1" x="158" y="125" width="15.5" height="15.5" fill-opacity="0.99"/>
<rect class="f1" x="22" y="142" width="15.5" height="15.5" fill-opacity="0.71"/>
<rect class="f1" x="39" y="142" width="15.5" height="15.5" fill-opacity="0.26"/>
<rect class="f1" x="56" y="142" width="15.5" height="15.5" fill-opacity="0.88"/>
<rect class="f1" x="73" y="142" width="15.5" height="15.5" fill-opacity="0.97"/>
<rect class="f1" x="90" y="142" width="15.5" height="15.5" fill-opacity="0.92"/>
<rect class="f1" x="107" y="142" width="15.5" height="15.5" fill-opacity="0.62"/>
<rect class="f1" x="124" y="142" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f1" x="141" y="142" width="15.5" height="15.5" fill-opacity="0.31"/>
<rect class="f1" x="158" y="142" width="15.5" height="15.5" fill-opacity="0.85"/>
<rect class="f1" x="22" y="159" width="15.5" height="15.5" fill-opacity="0.62"/>
<rect class="f1" x="39" y="159" width="15.5" height="15.5" fill-opacity="0.37"/>
<rect class="f1" x="56" y="159" width="15.5" height="15.5" fill-opacity="0.18"/>
<rect class="f1" x="73" y="159" width="15.5" height="15.5" fill-opacity="0.87"/>
<rect class="f1" x="90" y="159" width="15.5" height="15.5" fill-opacity="0.99"/>
<rect class="f1" x="107" y="159" width="15.5" height="15.5" fill-opacity="0.20"/>
<rect class="f1" x="124" y="159" width="15.5" height="15.5" fill-opacity="0.82"/>
<rect class="f1" x="141" y="159" width="15.5" height="15.5" fill-opacity="0.48"/>
<rect class="f1" x="158" y="159" width="15.5" height="15.5" fill-opacity="0.25"/>
<rect class="f1" x="22" y="176" width="15.5" height="15.5" fill-opacity="0.38"/>
<rect class="f1" x="39" y="176" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="56" y="176" width="15.5" height="15.5" fill-opacity="0.89"/>
<rect class="f1" x="73" y="176" width="15.5" height="15.5" fill-opacity="0.16"/>
<rect class="f1" x="90" y="176" width="15.5" height="15.5" fill-opacity="0.66"/>
<rect class="f1" x="107" y="176" width="15.5" height="15.5" fill-opacity="0.16"/>
<rect class="f1" x="124" y="176" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f1" x="141" y="176" width="15.5" height="15.5" fill-opacity="0.41"/>
<rect class="f1" x="158" y="176" width="15.5" height="15.5" fill-opacity="0.90"/>
<text x="98.5" y="214" class="t2" text-anchor="middle">81 separate weights</text>
<text x="98.5" y="231" class="t2" text-anchor="middle">fixed after training</text>
<text x="274.5" y="24" class="th" text-anchor="middle">Convolution</text>
<rect class="f2" x="198" y="40" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="215" y="40" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="232" y="40" width="15.5" height="15.5"/>
<rect class="box" x="249" y="40" width="15.5" height="15.5"/>
<rect class="box" x="266" y="40" width="15.5" height="15.5"/>
<rect class="box" x="283" y="40" width="15.5" height="15.5"/>
<rect class="box" x="300" y="40" width="15.5" height="15.5"/>
<rect class="box" x="317" y="40" width="15.5" height="15.5"/>
<rect class="box" x="334" y="40" width="15.5" height="15.5"/>
<rect class="f1" x="198" y="57" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="215" y="57" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="232" y="57" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="249" y="57" width="15.5" height="15.5"/>
<rect class="box" x="266" y="57" width="15.5" height="15.5"/>
<rect class="box" x="283" y="57" width="15.5" height="15.5"/>
<rect class="box" x="300" y="57" width="15.5" height="15.5"/>
<rect class="box" x="317" y="57" width="15.5" height="15.5"/>
<rect class="box" x="334" y="57" width="15.5" height="15.5"/>
<rect class="box" x="198" y="74" width="15.5" height="15.5"/>
<rect class="f1" x="215" y="74" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="232" y="74" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="249" y="74" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="266" y="74" width="15.5" height="15.5"/>
<rect class="box" x="283" y="74" width="15.5" height="15.5"/>
<rect class="box" x="300" y="74" width="15.5" height="15.5"/>
<rect class="box" x="317" y="74" width="15.5" height="15.5"/>
<rect class="box" x="334" y="74" width="15.5" height="15.5"/>
<rect class="box" x="198" y="91" width="15.5" height="15.5"/>
<rect class="box" x="215" y="91" width="15.5" height="15.5"/>
<rect class="f1" x="232" y="91" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="249" y="91" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="266" y="91" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="283" y="91" width="15.5" height="15.5"/>
<rect class="box" x="300" y="91" width="15.5" height="15.5"/>
<rect class="box" x="317" y="91" width="15.5" height="15.5"/>
<rect class="box" x="334" y="91" width="15.5" height="15.5"/>
<rect class="box" x="198" y="108" width="15.5" height="15.5"/>
<rect class="box" x="215" y="108" width="15.5" height="15.5"/>
<rect class="box" x="232" y="108" width="15.5" height="15.5"/>
<rect class="f1" x="249" y="108" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="266" y="108" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="283" y="108" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="300" y="108" width="15.5" height="15.5"/>
<rect class="box" x="317" y="108" width="15.5" height="15.5"/>
<rect class="box" x="334" y="108" width="15.5" height="15.5"/>
<rect class="box" x="198" y="125" width="15.5" height="15.5"/>
<rect class="box" x="215" y="125" width="15.5" height="15.5"/>
<rect class="box" x="232" y="125" width="15.5" height="15.5"/>
<rect class="box" x="249" y="125" width="15.5" height="15.5"/>
<rect class="f1" x="266" y="125" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="283" y="125" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="300" y="125" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="317" y="125" width="15.5" height="15.5"/>
<rect class="box" x="334" y="125" width="15.5" height="15.5"/>
<rect class="box" x="198" y="142" width="15.5" height="15.5"/>
<rect class="box" x="215" y="142" width="15.5" height="15.5"/>
<rect class="box" x="232" y="142" width="15.5" height="15.5"/>
<rect class="box" x="249" y="142" width="15.5" height="15.5"/>
<rect class="box" x="266" y="142" width="15.5" height="15.5"/>
<rect class="f1" x="283" y="142" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="300" y="142" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="317" y="142" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="334" y="142" width="15.5" height="15.5"/>
<rect class="box" x="198" y="159" width="15.5" height="15.5"/>
<rect class="box" x="215" y="159" width="15.5" height="15.5"/>
<rect class="box" x="232" y="159" width="15.5" height="15.5"/>
<rect class="box" x="249" y="159" width="15.5" height="15.5"/>
<rect class="box" x="266" y="159" width="15.5" height="15.5"/>
<rect class="box" x="283" y="159" width="15.5" height="15.5"/>
<rect class="f1" x="300" y="159" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="317" y="159" width="15.5" height="15.5" fill-opacity="0.75"/>
<rect class="f3" x="334" y="159" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="box" x="198" y="176" width="15.5" height="15.5"/>
<rect class="box" x="215" y="176" width="15.5" height="15.5"/>
<rect class="box" x="232" y="176" width="15.5" height="15.5"/>
<rect class="box" x="249" y="176" width="15.5" height="15.5"/>
<rect class="box" x="266" y="176" width="15.5" height="15.5"/>
<rect class="box" x="283" y="176" width="15.5" height="15.5"/>
<rect class="box" x="300" y="176" width="15.5" height="15.5"/>
<rect class="f1" x="317" y="176" width="15.5" height="15.5" fill-opacity="0.95"/>
<rect class="f2" x="334" y="176" width="15.5" height="15.5" fill-opacity="0.75"/>
<text x="274.5" y="214" class="t2" text-anchor="middle">3 weights, reused</text>
<text x="274.5" y="231" class="t2" text-anchor="middle">fixed after training</text>
<text x="450.5" y="24" class="th" text-anchor="middle">Recurrent</text>
<rect class="f1" x="374" y="40" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="391" y="40" width="15.5" height="15.5"/>
<rect class="box" x="408" y="40" width="15.5" height="15.5"/>
<rect class="box" x="425" y="40" width="15.5" height="15.5"/>
<rect class="box" x="442" y="40" width="15.5" height="15.5"/>
<rect class="box" x="459" y="40" width="15.5" height="15.5"/>
<rect class="box" x="476" y="40" width="15.5" height="15.5"/>
<rect class="box" x="493" y="40" width="15.5" height="15.5"/>
<rect class="box" x="510" y="40" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="57" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="391" y="57" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="408" y="57" width="15.5" height="15.5"/>
<rect class="box" x="425" y="57" width="15.5" height="15.5"/>
<rect class="box" x="442" y="57" width="15.5" height="15.5"/>
<rect class="box" x="459" y="57" width="15.5" height="15.5"/>
<rect class="box" x="476" y="57" width="15.5" height="15.5"/>
<rect class="box" x="493" y="57" width="15.5" height="15.5"/>
<rect class="box" x="510" y="57" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="74" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="391" y="74" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="408" y="74" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="425" y="74" width="15.5" height="15.5"/>
<rect class="box" x="442" y="74" width="15.5" height="15.5"/>
<rect class="box" x="459" y="74" width="15.5" height="15.5"/>
<rect class="box" x="476" y="74" width="15.5" height="15.5"/>
<rect class="box" x="493" y="74" width="15.5" height="15.5"/>
<rect class="box" x="510" y="74" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="91" width="15.5" height="15.5" fill-opacity="0.51"/>
<rect class="f1" x="391" y="91" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="408" y="91" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="425" y="91" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="442" y="91" width="15.5" height="15.5"/>
<rect class="box" x="459" y="91" width="15.5" height="15.5"/>
<rect class="box" x="476" y="91" width="15.5" height="15.5"/>
<rect class="box" x="493" y="91" width="15.5" height="15.5"/>
<rect class="box" x="510" y="91" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="108" width="15.5" height="15.5" fill-opacity="0.41"/>
<rect class="f1" x="391" y="108" width="15.5" height="15.5" fill-opacity="0.51"/>
<rect class="f1" x="408" y="108" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="425" y="108" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="442" y="108" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="459" y="108" width="15.5" height="15.5"/>
<rect class="box" x="476" y="108" width="15.5" height="15.5"/>
<rect class="box" x="493" y="108" width="15.5" height="15.5"/>
<rect class="box" x="510" y="108" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="125" width="15.5" height="15.5" fill-opacity="0.33"/>
<rect class="f1" x="391" y="125" width="15.5" height="15.5" fill-opacity="0.41"/>
<rect class="f1" x="408" y="125" width="15.5" height="15.5" fill-opacity="0.51"/>
<rect class="f1" x="425" y="125" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="442" y="125" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="459" y="125" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="476" y="125" width="15.5" height="15.5"/>
<rect class="box" x="493" y="125" width="15.5" height="15.5"/>
<rect class="box" x="510" y="125" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="142" width="15.5" height="15.5" fill-opacity="0.26"/>
<rect class="f1" x="391" y="142" width="15.5" height="15.5" fill-opacity="0.33"/>
<rect class="f1" x="408" y="142" width="15.5" height="15.5" fill-opacity="0.41"/>
<rect class="f1" x="425" y="142" width="15.5" height="15.5" fill-opacity="0.51"/>
<rect class="f1" x="442" y="142" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="459" y="142" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="476" y="142" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="493" y="142" width="15.5" height="15.5"/>
<rect class="box" x="510" y="142" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="159" width="15.5" height="15.5" fill-opacity="0.21"/>
<rect class="f1" x="391" y="159" width="15.5" height="15.5" fill-opacity="0.26"/>
<rect class="f1" x="408" y="159" width="15.5" height="15.5" fill-opacity="0.33"/>
<rect class="f1" x="425" y="159" width="15.5" height="15.5" fill-opacity="0.41"/>
<rect class="f1" x="442" y="159" width="15.5" height="15.5" fill-opacity="0.51"/>
<rect class="f1" x="459" y="159" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="476" y="159" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="493" y="159" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="510" y="159" width="15.5" height="15.5"/>
<rect class="f1" x="374" y="176" width="15.5" height="15.5" fill-opacity="0.17"/>
<rect class="f1" x="391" y="176" width="15.5" height="15.5" fill-opacity="0.21"/>
<rect class="f1" x="408" y="176" width="15.5" height="15.5" fill-opacity="0.26"/>
<rect class="f1" x="425" y="176" width="15.5" height="15.5" fill-opacity="0.33"/>
<rect class="f1" x="442" y="176" width="15.5" height="15.5" fill-opacity="0.41"/>
<rect class="f1" x="459" y="176" width="15.5" height="15.5" fill-opacity="0.51"/>
<rect class="f1" x="476" y="176" width="15.5" height="15.5" fill-opacity="0.64"/>
<rect class="f1" x="493" y="176" width="15.5" height="15.5" fill-opacity="0.80"/>
<rect class="f1" x="510" y="176" width="15.5" height="15.5" fill-opacity="1.00"/>
<text x="450.5" y="214" class="t2" text-anchor="middle">one weight, reused</text>
<text x="450.5" y="231" class="t2" text-anchor="middle">through the state</text>
<text x="626.5" y="24" class="th" text-anchor="middle">Causal attention</text>
<rect class="f1" x="550" y="40" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="567" y="40" width="15.5" height="15.5"/>
<rect class="box" x="584" y="40" width="15.5" height="15.5"/>
<rect class="box" x="601" y="40" width="15.5" height="15.5"/>
<rect class="box" x="618" y="40" width="15.5" height="15.5"/>
<rect class="box" x="635" y="40" width="15.5" height="15.5"/>
<rect class="box" x="652" y="40" width="15.5" height="15.5"/>
<rect class="box" x="669" y="40" width="15.5" height="15.5"/>
<rect class="box" x="686" y="40" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="57" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="567" y="57" width="15.5" height="15.5" fill-opacity="0.82"/>
<rect class="box" x="584" y="57" width="15.5" height="15.5"/>
<rect class="box" x="601" y="57" width="15.5" height="15.5"/>
<rect class="box" x="618" y="57" width="15.5" height="15.5"/>
<rect class="box" x="635" y="57" width="15.5" height="15.5"/>
<rect class="box" x="652" y="57" width="15.5" height="15.5"/>
<rect class="box" x="669" y="57" width="15.5" height="15.5"/>
<rect class="box" x="686" y="57" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="74" width="15.5" height="15.5" fill-opacity="0.28"/>
<rect class="f1" x="567" y="74" width="15.5" height="15.5" fill-opacity="0.19"/>
<rect class="f1" x="584" y="74" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="box" x="601" y="74" width="15.5" height="15.5"/>
<rect class="box" x="618" y="74" width="15.5" height="15.5"/>
<rect class="box" x="635" y="74" width="15.5" height="15.5"/>
<rect class="box" x="652" y="74" width="15.5" height="15.5"/>
<rect class="box" x="669" y="74" width="15.5" height="15.5"/>
<rect class="box" x="686" y="74" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="91" width="15.5" height="15.5" fill-opacity="0.74"/>
<rect class="f1" x="567" y="91" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="584" y="91" width="15.5" height="15.5" fill-opacity="0.37"/>
<rect class="f1" x="601" y="91" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="box" x="618" y="91" width="15.5" height="15.5"/>
<rect class="box" x="635" y="91" width="15.5" height="15.5"/>
<rect class="box" x="652" y="91" width="15.5" height="15.5"/>
<rect class="box" x="669" y="91" width="15.5" height="15.5"/>
<rect class="box" x="686" y="91" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="108" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="f1" x="567" y="108" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="584" y="108" width="15.5" height="15.5" fill-opacity="0.27"/>
<rect class="f1" x="601" y="108" width="15.5" height="15.5" fill-opacity="0.18"/>
<rect class="f1" x="618" y="108" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="box" x="635" y="108" width="15.5" height="15.5"/>
<rect class="box" x="652" y="108" width="15.5" height="15.5"/>
<rect class="box" x="669" y="108" width="15.5" height="15.5"/>
<rect class="box" x="686" y="108" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="125" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="567" y="125" width="15.5" height="15.5" fill-opacity="0.14"/>
<rect class="f1" x="584" y="125" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="f1" x="601" y="125" width="15.5" height="15.5" fill-opacity="0.12"/>
<rect class="f1" x="618" y="125" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="f1" x="635" y="125" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="box" x="652" y="125" width="15.5" height="15.5"/>
<rect class="box" x="669" y="125" width="15.5" height="15.5"/>
<rect class="box" x="686" y="125" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="142" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="f1" x="567" y="142" width="15.5" height="15.5" fill-opacity="0.22"/>
<rect class="f1" x="584" y="142" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="601" y="142" width="15.5" height="15.5" fill-opacity="0.06"/>
<rect class="f1" x="618" y="142" width="15.5" height="15.5" fill-opacity="0.13"/>
<rect class="f1" x="635" y="142" width="15.5" height="15.5" fill-opacity="0.37"/>
<rect class="f1" x="652" y="142" width="15.5" height="15.5" fill-opacity="0.86"/>
<rect class="box" x="669" y="142" width="15.5" height="15.5"/>
<rect class="box" x="686" y="142" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="159" width="15.5" height="15.5" fill-opacity="0.47"/>
<rect class="f1" x="567" y="159" width="15.5" height="15.5" fill-opacity="0.28"/>
<rect class="f1" x="584" y="159" width="15.5" height="15.5" fill-opacity="0.99"/>
<rect class="f1" x="601" y="159" width="15.5" height="15.5" fill-opacity="0.45"/>
<rect class="f1" x="618" y="159" width="15.5" height="15.5" fill-opacity="0.24"/>
<rect class="f1" x="635" y="159" width="15.5" height="15.5" fill-opacity="0.91"/>
<rect class="f1" x="652" y="159" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="669" y="159" width="15.5" height="15.5" fill-opacity="0.09"/>
<rect class="box" x="686" y="159" width="15.5" height="15.5"/>
<rect class="f1" x="550" y="176" width="15.5" height="15.5" fill-opacity="0.96"/>
<rect class="f1" x="567" y="176" width="15.5" height="15.5" fill-opacity="0.27"/>
<rect class="f1" x="584" y="176" width="15.5" height="15.5" fill-opacity="0.15"/>
<rect class="f1" x="601" y="176" width="15.5" height="15.5" fill-opacity="0.08"/>
<rect class="f1" x="618" y="176" width="15.5" height="15.5" fill-opacity="1.00"/>
<rect class="f1" x="635" y="176" width="15.5" height="15.5" fill-opacity="0.12"/>
<rect class="f1" x="652" y="176" width="15.5" height="15.5" fill-opacity="0.63"/>
<rect class="f1" x="669" y="176" width="15.5" height="15.5" fill-opacity="0.65"/>
<rect class="f1" x="686" y="176" width="15.5" height="15.5" fill-opacity="0.06"/>
<text x="626.5" y="214" class="t2" text-anchor="middle">no stored pattern:</text>
<text x="626.5" y="231" class="t2" text-anchor="middle">computed from the input</text>
</svg>
<figcaption>How output position (row) reads input position (column) for a sequence of nine. In the dense and attention panels, a stronger colour means a larger weight. In the convolution panel each colour is one shared weight. In the recurrent panel, influence passes through every step in between and here fades by 0.8 per step.</figcaption>
</figure>

Each pattern is a bet about the data, called an **inductive bias**. A convolution bets that nearby inputs matter and that a useful detector is useful everywhere. A recurrence bets that the past can be summarized. Attention bets on very little, so it has to learn from data what the others assume. Strong assumptions help when data is scarce and get in the way when it is plentiful, which is why the field has drifted toward weaker ones as datasets grew.

| Family | How positions are mixed | Built-in assumption | Parallel training over positions? | Memory during generation |
|--------|------------------|----------------|-----------------------------------|------------------------------|
| MLP | Dense layer over a flat vector | None | n/a | n/a |
| CNN | Small shared filters | Locality, translation equivariance | Yes | Fixed window |
| RNN, LSTM, GRU | State updated step by step | Order; the past fits in a vector | No | Fixed-size state |
| Transformer | Weights computed from content | Almost none; order must be added | Yes | Cache that grows with length |
| State space, linear attention | Linear state update with input-dependent gates | Order; the past fits in a (larger) state | Yes | Fixed-size state |

### The family tree in 2016

The families above are the ones still in wide use. A well-known chart from 2016 shows how many more shapes had been tried by then.

<figure class="fig">
<a href="{{ '/images/neural-networks.png' | relative_url }}"><img src="{{ '/images/neural-networks.png' | relative_url }}" width="720" height="1039" loading="lazy" alt="Chart titled A mostly complete chart of Neural Networks. A colour key names the cell types: input, hidden, output, recurrent, memory, kernel and convolution cells. Below it, 27 small node-and-line diagrams run from the perceptron and feed-forward networks through recurrent networks, autoencoders, Markov chains, Hopfield and Boltzmann machines, convolutional networks, adversarial networks and echo state networks to residual networks, Kohonen networks, support vector machines and neural Turing machines."></a>
<figcaption>“A mostly complete chart of Neural Networks”, © 2016 Fjodor van Veen, from <a href="https://www.asimovinstitute.org/neural-network-zoo/">The Neural Network Zoo</a>, Asimov Institute. Select the chart for full size. <strong>Still in use:</strong> feed-forward, convolutional and residual networks, and variational autoencoders, which compress images for many image generators. LSTMs, GRUs and GANs keep narrower roles. <strong>Now mostly of historical interest:</strong> Boltzmann machines, deep belief networks and Kohonen maps. <strong>Missing, because they came later or became practical later:</strong> Transformers (2017), diffusion models (competitive from 2020) and structured state-space models (S4, 2021).</figcaption>
</figure>

Read it as a map of connections only. It does not show which weights are shared, which is most of what separates a convolution from a dense layer, and a few entries (Markov chains, support vector machines) are not neural networks in the usual sense. The author's 2019 revision of the page dropped support vector machines and added attention networks. Diffusion is also not a wiring pattern: it is a way of training and sampling, and the network inside is usually a U-Net or a Transformer ([Generative Models](generative-models.html)).

## The Multilayer Perceptron

The multilayer perceptron (MLP) stacks fully connected layers, each an affine map followed by a pointwise nonlinearity $\phi$:

$$\mathbf{h}^{(\ell)} = \phi\!\left(W_\ell\, \mathbf{h}^{(\ell-1)} + \mathbf{b}_\ell\right), \qquad \mathbf{h}^{(0)} = \mathbf{x}$$

Without $\phi$ the stack collapses to a single affine map and depth adds nothing. You can watch this happen in the [neural network lab](deep-learning-theory.html#lab-neural-network) by switching the activation off.

| Activation | Definition | Where it is used |
|------------|------------|------------------|
| ReLU | $\max(0, z)$ | CNNs and most networks before 2020 |
| GELU | $z\,\Phi(z)$, with $\Phi$ the standard normal CDF | BERT, GPT-2, ViT |
| SiLU (Swish) | $z\,\sigma(z)$ | EfficientNet; inside SwiGLU |
| SwiGLU | $\mathrm{SiLU}(W_1 \mathbf{x}) \odot W_3 \mathbf{x}$ | Feed-forward block of most current language models |
| sigmoid, tanh | $1/(1+e^{-z})$, $\tanh z$ | Gates in LSTMs, GRUs and state-space models |

MLPs survive inside every architecture below. The feed-forward block of a Transformer is an MLP applied to each token separately, and it holds most of the weights of each layer: two thirds in the 2017 design, about 80% in Llama 3.1 8B.

On their own they scale badly to images. A $224 \times 224 \times 3$ image has 150,528 numbers, so every hidden unit needs 150,528 weights, and a feature learned in one corner has to be learned again in every other.

## Convolutional Neural Networks

A convolutional layer answers both problems with one idea: use a small filter and slide it over the whole image. A detector for a vertical edge needs only a few pixels, and it is just as useful at the top left as at the bottom right.

### The convolution operation

{% include lab.html id="convolution" title="Slide a kernel over an image" caption="Drag the window on either picture and follow the arithmetic below, or press Play to watch the output being filled in. The Sobel kernel gives zero wherever left and right match, so flat regions and horizontal edges vanish, while vertical edges, and more weakly slanted ones, remain. Then type your own weights. In a CNN nobody chooses these numbers: training does." %}

Deep-learning libraries compute cross-correlation (no flipping of the kernel) and call it convolution. Each output channel $c'$ sums over the window and over all $C$ input channels:

$$Y_{c',i,j} = b_{c'} + \sum_{c=1}^{C}\sum_{m=0}^{k-1}\sum_{n=0}^{k-1} K_{c',c,m,n}\, X_{c,\,i+m,\,j+n}$$

With input width $W$, kernel size $k$, padding $p$ and stride $s$, the output width is

$$W_{\text{out}} = \left\lfloor \frac{W - k + 2p}{s} \right\rfloor + 1$$

The layer has $k^2 C C' + C'$ parameters, whatever the size of the image. The first layer of a VGG network, 64 filters of $3 \times 3$ on an RGB image, has $9 \cdot 3 \cdot 64 + 64 = 1{,}792$. A dense layer between the same input and output would need $150{,}528 \times 3{,}211{,}264$, about 480 billion.

### Why convolution suits images

- **Locality.** Edges and textures are decided by a small neighbourhood.
- **Weight sharing.** One filter is used everywhere, so shifting the input shifts the feature map (**translation equivariance**). Something learned in one place works in all of them.
- **Hierarchy.** Each layer sees a wider patch of the image than the one below, so edges combine into motifs, motifs into parts and parts into objects.

How fast the view widens depends on stride. The **receptive field** of a unit is the set of input pixels that can affect it. A stack of $L$ stride-1 layers with kernel $k$ reaches only $1 + L(k-1)$ pixels. Downsampling compounds:

<figure class="fig fig--small">
<svg viewBox="0 0 480 340" role="img" aria-label="Receptive field growth with and without stride">
<text x="20" y="22" class="th">Kernel 3, stride 1</text>
<rect class="box" x="20" y="142" width="16" height="18"/>
<rect class="box" x="39" y="142" width="16" height="18"/>
<rect class="box" x="58" y="142" width="16" height="18"/>
<rect class="box" x="77" y="142" width="16" height="18"/>
<rect class="box" x="96" y="142" width="16" height="18"/>
<rect class="w1" x="115" y="142" width="16" height="18"/>
<rect class="w1" x="134" y="142" width="16" height="18"/>
<rect class="w1" x="153" y="142" width="16" height="18"/>
<rect class="w1" x="172" y="142" width="16" height="18"/>
<rect class="w1" x="191" y="142" width="16" height="18"/>
<rect class="w1" x="210" y="142" width="16" height="18"/>
<rect class="w1" x="229" y="142" width="16" height="18"/>
<rect class="box" x="248" y="142" width="16" height="18"/>
<rect class="box" x="267" y="142" width="16" height="18"/>
<rect class="box" x="286" y="142" width="16" height="18"/>
<rect class="box" x="305" y="142" width="16" height="18"/>
<rect class="box" x="324" y="142" width="16" height="18"/>
<text x="353" y="155" class="t2">input</text>
<rect class="box" x="20" y="106" width="16" height="18"/>
<rect class="box" x="39" y="106" width="16" height="18"/>
<rect class="box" x="58" y="106" width="16" height="18"/>
<rect class="box" x="77" y="106" width="16" height="18"/>
<rect class="box" x="96" y="106" width="16" height="18"/>
<rect class="box" x="115" y="106" width="16" height="18"/>
<rect class="w1" x="134" y="106" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M142 124L123 142"/>
<path class="edge" stroke-opacity="0.45" d="M142 124L142 142"/>
<path class="edge" stroke-opacity="0.45" d="M142 124L161 142"/>
<rect class="w1" x="153" y="106" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M161 124L142 142"/>
<path class="edge" stroke-opacity="0.45" d="M161 124L161 142"/>
<path class="edge" stroke-opacity="0.45" d="M161 124L180 142"/>
<rect class="w1" x="172" y="106" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M180 124L161 142"/>
<path class="edge" stroke-opacity="0.45" d="M180 124L180 142"/>
<path class="edge" stroke-opacity="0.45" d="M180 124L199 142"/>
<rect class="w1" x="191" y="106" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M199 124L180 142"/>
<path class="edge" stroke-opacity="0.45" d="M199 124L199 142"/>
<path class="edge" stroke-opacity="0.45" d="M199 124L218 142"/>
<rect class="w1" x="210" y="106" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M218 124L199 142"/>
<path class="edge" stroke-opacity="0.45" d="M218 124L218 142"/>
<path class="edge" stroke-opacity="0.45" d="M218 124L237 142"/>
<rect class="box" x="229" y="106" width="16" height="18"/>
<rect class="box" x="248" y="106" width="16" height="18"/>
<rect class="box" x="267" y="106" width="16" height="18"/>
<rect class="box" x="286" y="106" width="16" height="18"/>
<rect class="box" x="305" y="106" width="16" height="18"/>
<rect class="box" x="324" y="106" width="16" height="18"/>
<text x="353" y="119" class="t2">layer 1: 3 wide</text>
<rect class="box" x="20" y="70" width="16" height="18"/>
<rect class="box" x="39" y="70" width="16" height="18"/>
<rect class="box" x="58" y="70" width="16" height="18"/>
<rect class="box" x="77" y="70" width="16" height="18"/>
<rect class="box" x="96" y="70" width="16" height="18"/>
<rect class="box" x="115" y="70" width="16" height="18"/>
<rect class="box" x="134" y="70" width="16" height="18"/>
<rect class="w1" x="153" y="70" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M161 88L142 106"/>
<path class="edge" stroke-opacity="0.45" d="M161 88L161 106"/>
<path class="edge" stroke-opacity="0.45" d="M161 88L180 106"/>
<rect class="w1" x="172" y="70" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M180 88L161 106"/>
<path class="edge" stroke-opacity="0.45" d="M180 88L180 106"/>
<path class="edge" stroke-opacity="0.45" d="M180 88L199 106"/>
<rect class="w1" x="191" y="70" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M199 88L180 106"/>
<path class="edge" stroke-opacity="0.45" d="M199 88L199 106"/>
<path class="edge" stroke-opacity="0.45" d="M199 88L218 106"/>
<rect class="box" x="210" y="70" width="16" height="18"/>
<rect class="box" x="229" y="70" width="16" height="18"/>
<rect class="box" x="248" y="70" width="16" height="18"/>
<rect class="box" x="267" y="70" width="16" height="18"/>
<rect class="box" x="286" y="70" width="16" height="18"/>
<rect class="box" x="305" y="70" width="16" height="18"/>
<rect class="box" x="324" y="70" width="16" height="18"/>
<text x="353" y="83" class="t2">layer 2: 5 wide</text>
<rect class="box" x="20" y="34" width="16" height="18"/>
<rect class="box" x="39" y="34" width="16" height="18"/>
<rect class="box" x="58" y="34" width="16" height="18"/>
<rect class="box" x="77" y="34" width="16" height="18"/>
<rect class="box" x="96" y="34" width="16" height="18"/>
<rect class="box" x="115" y="34" width="16" height="18"/>
<rect class="box" x="134" y="34" width="16" height="18"/>
<rect class="box" x="153" y="34" width="16" height="18"/>
<rect class="w2" x="172" y="34" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M180 52L161 70"/>
<path class="edge" stroke-opacity="0.45" d="M180 52L180 70"/>
<path class="edge" stroke-opacity="0.45" d="M180 52L199 70"/>
<rect class="box" x="191" y="34" width="16" height="18"/>
<rect class="box" x="210" y="34" width="16" height="18"/>
<rect class="box" x="229" y="34" width="16" height="18"/>
<rect class="box" x="248" y="34" width="16" height="18"/>
<rect class="box" x="267" y="34" width="16" height="18"/>
<rect class="box" x="286" y="34" width="16" height="18"/>
<rect class="box" x="305" y="34" width="16" height="18"/>
<rect class="box" x="324" y="34" width="16" height="18"/>
<text x="353" y="47" class="t2">layer 3: 7 wide</text>
<text x="20" y="194" class="th">Kernel 3, stride 2</text>
<rect class="box" x="20" y="314" width="16" height="18"/>
<rect class="w1" x="39" y="314" width="16" height="18"/>
<rect class="w1" x="58" y="314" width="16" height="18"/>
<rect class="w1" x="77" y="314" width="16" height="18"/>
<rect class="w1" x="96" y="314" width="16" height="18"/>
<rect class="w1" x="115" y="314" width="16" height="18"/>
<rect class="w1" x="134" y="314" width="16" height="18"/>
<rect class="w1" x="153" y="314" width="16" height="18"/>
<rect class="w1" x="172" y="314" width="16" height="18"/>
<rect class="w1" x="191" y="314" width="16" height="18"/>
<rect class="w1" x="210" y="314" width="16" height="18"/>
<rect class="w1" x="229" y="314" width="16" height="18"/>
<rect class="w1" x="248" y="314" width="16" height="18"/>
<rect class="w1" x="267" y="314" width="16" height="18"/>
<rect class="w1" x="286" y="314" width="16" height="18"/>
<rect class="w1" x="305" y="314" width="16" height="18"/>
<rect class="box" x="324" y="314" width="16" height="18"/>
<text x="353" y="327" class="t2">input</text>
<rect class="box" x="20" y="278" width="16" height="18"/>
<rect class="w1" x="58" y="278" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M66 296L47 314"/>
<path class="edge" stroke-opacity="0.45" d="M66 296L66 314"/>
<path class="edge" stroke-opacity="0.45" d="M66 296L85 314"/>
<rect class="w1" x="96" y="278" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M104 296L85 314"/>
<path class="edge" stroke-opacity="0.45" d="M104 296L104 314"/>
<path class="edge" stroke-opacity="0.45" d="M104 296L123 314"/>
<rect class="w1" x="134" y="278" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M142 296L123 314"/>
<path class="edge" stroke-opacity="0.45" d="M142 296L142 314"/>
<path class="edge" stroke-opacity="0.45" d="M142 296L161 314"/>
<rect class="w1" x="172" y="278" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M180 296L161 314"/>
<path class="edge" stroke-opacity="0.45" d="M180 296L180 314"/>
<path class="edge" stroke-opacity="0.45" d="M180 296L199 314"/>
<rect class="w1" x="210" y="278" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M218 296L199 314"/>
<path class="edge" stroke-opacity="0.45" d="M218 296L218 314"/>
<path class="edge" stroke-opacity="0.45" d="M218 296L237 314"/>
<rect class="w1" x="248" y="278" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M256 296L237 314"/>
<path class="edge" stroke-opacity="0.45" d="M256 296L256 314"/>
<path class="edge" stroke-opacity="0.45" d="M256 296L275 314"/>
<rect class="w1" x="286" y="278" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M294 296L275 314"/>
<path class="edge" stroke-opacity="0.45" d="M294 296L294 314"/>
<path class="edge" stroke-opacity="0.45" d="M294 296L313 314"/>
<rect class="box" x="324" y="278" width="16" height="18"/>
<text x="353" y="291" class="t2">layer 1: 3 wide</text>
<rect class="box" x="20" y="242" width="16" height="18"/>
<rect class="w1" x="96" y="242" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M104 260L66 278"/>
<path class="edge" stroke-opacity="0.45" d="M104 260L104 278"/>
<path class="edge" stroke-opacity="0.45" d="M104 260L142 278"/>
<rect class="w1" x="172" y="242" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M180 260L142 278"/>
<path class="edge" stroke-opacity="0.45" d="M180 260L180 278"/>
<path class="edge" stroke-opacity="0.45" d="M180 260L218 278"/>
<rect class="w1" x="248" y="242" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M256 260L218 278"/>
<path class="edge" stroke-opacity="0.45" d="M256 260L256 278"/>
<path class="edge" stroke-opacity="0.45" d="M256 260L294 278"/>
<rect class="box" x="324" y="242" width="16" height="18"/>
<text x="353" y="255" class="t2">layer 2: 7 wide</text>
<rect class="box" x="20" y="206" width="16" height="18"/>
<rect class="w2" x="172" y="206" width="16" height="18"/>
<path class="edge" stroke-opacity="0.45" d="M180 224L104 242"/>
<path class="edge" stroke-opacity="0.45" d="M180 224L180 242"/>
<path class="edge" stroke-opacity="0.45" d="M180 224L256 242"/>
<rect class="box" x="324" y="206" width="16" height="18"/>
<text x="353" y="219" class="t2">layer 3: 15 wide</text>
</svg>
<figcaption>The input cells that one unit in layer 3 can see. Stride 1 adds two cells per layer; stride 2 doubles the spacing every layer and reaches 15 cells. The layer labels give the receptive field of one unit in that layer.</figcaption>
</figure>

The receptive field is an upper limit. In practice the pixels near its centre dominate, because far more paths lead from them to the output, so the *effective* receptive field is a good deal smaller ([Luo et al., 2016](https://arxiv.org/abs/1701.04128)). This is one reason later CNNs went back to large kernels.

### Efficient convolutions

A standard convolution mixes space and channels at once. A **depthwise-separable** one splits the work: a $k \times k$ filter per channel, then a $1 \times 1$ convolution across channels. The weight count falls from $k^2 C C'$ to $k^2 C + C C'$. For $k = 3$ and $C = C' = 128$ that is 147,456 against 17,536, a factor of 8.4. MobileNet, EfficientNet and ConvNeXt are built this way.

### Residual connections

Before 2015, making a plain network deeper eventually made it worse, even on the training set. ResNet's block

$$\mathbf{y} = \mathbf{x} + \mathcal{F}(\mathbf{x})$$

lets a layer do nothing by setting $\mathcal{F}$ to zero, so extra depth cannot easily hurt. It also gives gradients a direct route backward, because the Jacobian is $I + \partial\mathcal{F}/\partial\mathbf{x}$. Networks of more than 100 layers became routine, and every architecture since, the Transformer included, uses the same trick.

### Landmark CNNs

| Model | Year | What it added |
|-------|------|--------------|
| LeNet-5 | 1998 | Convolution, pooling and a dense classifier, for reading digits |
| AlexNet | 2012 | ReLU, dropout and GPU training; won ImageNet by a wide margin |
| VGG | 2014 | Depth from uniform $3 \times 3$ filters |
| ResNet | 2015 | Residual connections; 152 layers |
| MobileNet, EfficientNet | 2017, 2019 | Depthwise-separable convolution; joint scaling of width, depth and resolution |
| ConvNeXt, V2 | 2022, 2023 | A ResNet with Transformer-era choices ($7 \times 7$ depthwise kernels, LayerNorm, GELU); matches Swin Transformers at similar compute |

CNNs remain the usual choice for small datasets, real-time detection, on-device vision and segmentation with U-Nets.

## Recurrent Networks

A recurrent network reads a sequence one element at a time and keeps a hidden state that summarizes everything so far. RNNs were the standard for text and speech until about 2018. Their central idea, a state of fixed size, has returned in the [models at the end of this page](#beyond-transformers-subquadratic-sequence-models).

### The vanilla RNN

$$\mathbf{h}_t = \tanh\!\left(W_{hh}\,\mathbf{h}_{t-1} + W_{xh}\,\mathbf{x}_t + \mathbf{b}_h\right), \qquad \mathbf{y}_t = W_{hy}\,\mathbf{h}_t + \mathbf{b}_y$$

The same weights are used at every step. Training unrolls the recurrence into a deep network and differentiates it (**backpropagation through time**). The gradient that reaches back $k$ steps contains a product of $k$ Jacobians, each a multiple of $W_{hh}$.

That product is the problem. If each step scales the gradient by 0.9, a signal from 100 steps ago arrives at $0.9^{100} \approx 3 \times 10^{-5}$ of its size, and the network cannot learn that the distant input mattered. If each step scales it by 1.1, it arrives 14,000 times too large. Clipping the gradient norm handles the second case. Nothing simple handles the first: when the largest singular value of $W_{hh}$ is below 1, gradients through a tanh RNN *must* vanish.

### Long Short-Term Memory

The LSTM (Hochreiter & Schmidhuber, 1997) adds a second state, the **cell state** $\mathbf{c}_t$, that is changed only by scaling and adding.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="LSTM cell with forget, input and output gates acting on a cell state">
<defs><marker id="lstm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="box" x="96" y="40" width="520" height="250" rx="8"/>
<path class="s2" d="M20 80H200"/>
<path class="s2" d="M232 80H384"/>
<path class="s2" d="M416 80H690"/>
<text x="20" y="68">c</text>
<text x="30" y="72" class="t2">t−1</text>
<text x="664" y="68">c</text>
<text x="674" y="72" class="t2">t</text>
<text x="520" y="68" class="t2">cell state</text>
<path class="edge" d="M20 262L528 262"/>
<text x="20" y="250">h</text>
<text x="30" y="254" class="t2">t−1</text>
<path class="edge" d="M60 318V262"/>
<text x="70" y="314">x</text>
<text x="79" y="318" class="t2">t</text>
<path class="edge" d="M216 262V236" marker-end="url(#lstm)"/>
<rect class="w1" x="190" y="204" width="52" height="30" rx="5"/>
<text x="216" y="224" text-anchor="middle">σ</text>
<text x="184" y="200" class="t2" text-anchor="end">forget f</text>
<path class="edge" d="M320 262V236" marker-end="url(#lstm)"/>
<rect class="w1" x="294" y="204" width="52" height="30" rx="5"/>
<text x="320" y="224" text-anchor="middle">σ</text>
<text x="316" y="200" class="t2" text-anchor="end">input i</text>
<path class="edge" d="M400 262V236" marker-end="url(#lstm)"/>
<rect class="w3" x="374" y="204" width="52" height="30" rx="5"/>
<text x="400" y="224" text-anchor="middle">tanh</text>
<text x="408" y="200" class="t2">new c̃</text>
<path class="edge" d="M528 262V236" marker-end="url(#lstm)"/>
<rect class="w1" x="502" y="204" width="52" height="30" rx="5"/>
<text x="528" y="224" text-anchor="middle">σ</text>
<text x="522" y="196" class="t2" text-anchor="end">output o</text>
<path class="edge" d="M216 204V98" marker-end="url(#lstm)"/>
<path class="edge" d="M320 204V150H382" marker-end="url(#lstm)"/>
<path class="edge" d="M400 204V168" marker-end="url(#lstm)"/>
<path class="edge" d="M400 132V98" marker-end="url(#lstm)"/>
<circle class="hot" cx="216" cy="80" r="16"/>
<text x="216" y="85" text-anchor="middle">×</text>
<circle class="hot" cx="400" cy="80" r="16"/>
<text x="400" y="85" text-anchor="middle">+</text>
<circle class="hot" cx="400" cy="150" r="16"/>
<text x="400" y="155" text-anchor="middle">×</text>
<path class="edge" d="M580 80V104" marker-end="url(#lstm)"/>
<rect class="w3" x="554" y="106" width="52" height="28" rx="5"/>
<text x="580" y="125" text-anchor="middle">tanh</text>
<path class="edge" d="M580 134V160" marker-end="url(#lstm)"/>
<circle class="hot" cx="580" cy="178" r="16"/>
<text x="580" y="183" text-anchor="middle">×</text>
<path class="edge" d="M528 204V178H562" marker-end="url(#lstm)"/>
<path class="edge" d="M580 194V262H690" marker-end="url(#lstm)"/>
<text x="664" y="250">h</text>
<text x="674" y="254" class="t2">t</text>
</svg>
<figcaption>An LSTM step. The cell state (orange) runs straight through: it is scaled by the forget gate and added to, and never passes through a weight matrix or a squashing function. That straight path is what lets gradients survive. The gates (σ) read the previous hidden state and the current input.</figcaption>
</figure>

With $[\cdot,\cdot]$ for concatenation:

$$\mathbf{f}_t = \sigma\!\left(W_f\,[\mathbf{h}_{t-1},\,\mathbf{x}_t] + \mathbf{b}_f\right), \quad \mathbf{i}_t = \sigma\!\left(W_i\,[\mathbf{h}_{t-1},\,\mathbf{x}_t] + \mathbf{b}_i\right), \quad \mathbf{o}_t = \sigma\!\left(W_o\,[\mathbf{h}_{t-1},\,\mathbf{x}_t] + \mathbf{b}_o\right)$$

$$\tilde{\mathbf{c}}_t = \tanh\!\left(W_c\,[\mathbf{h}_{t-1},\,\mathbf{x}_t] + \mathbf{b}_c\right), \qquad \mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$$

Along the cell state, going back one step multiplies the gradient by $\mathbf{f}_t$ and by nothing else. The network can learn to hold a gate near 1: at $f = 0.99$, 37% of the signal survives 100 steps. Initializing the forget-gate bias to 1 or 2, so that the gates start open, is a small change that helps noticeably.

### Gated Recurrent Unit

The GRU (Cho et al., 2014) merges the two states and uses two gates. One gate $\mathbf{z}_t$ sets how much of the old state to replace, the other $\mathbf{r}_t$ how much of it the replacement may see:

$$\mathbf{z}_t = \sigma\!\left(W_z\,[\mathbf{h}_{t-1},\,\mathbf{x}_t]\right), \qquad \mathbf{r}_t = \sigma\!\left(W_r\,[\mathbf{h}_{t-1},\,\mathbf{x}_t]\right)$$

$$\tilde{\mathbf{h}}_t = \tanh\!\left(W_h\,[\mathbf{r}_t \odot \mathbf{h}_{t-1},\,\mathbf{x}_t]\right), \qquad \mathbf{h}_t = (1 - \mathbf{z}_t)\odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

It has three quarters of the LSTM's weights and often performs as well.

### Limitations and current status

Two problems remain after gating. Step $t$ cannot start before step $t-1$ has finished, so training does not parallelize along the sequence. And everything known about the past has to fit in one vector of fixed size. Attention removes both, at quadratic cost. LSTMs and GRUs are still used for streaming signals on small devices.

## Attention and the Transformer

The Transformer (Vaswani et al., 2017) drops the recurrence. Every token looks directly at every other, in one parallel step, and decides from content how much to take from each. It is the basis of essentially every current language model. This section gives the core; [Inside the Transformer](../../llm/transformer-internals.html) works through the arithmetic with numbers and an interactive attention head.

### Scaled dot-product attention

Each token emits three vectors: a **query** (what am I looking for?), a **key** (what do I offer?) and a **value** (what do I pass on?). Stacked as rows for $n$ tokens:

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{d_k}} + M\right) V$$

Row $i$ of the softmax is a set of weights over positions that sums to 1, and the output for token $i$ is that weighted average of the values. Two details matter:

- **The scale.** If query and key components have unit variance, their dot product has variance $d_k$. With $d_k = 128$ the scores would have a standard deviation of 11, the softmax would be nearly one-hot, and its gradient nearly zero. Dividing by $\sqrt{d_k}$ brings it back to 1.
- **The mask.** Causal models set $M_{ij} = -\infty$ for $j > i$, so no token sees its future. One pass over a sequence then gives a training example at every position.

### Multi-head attention

One softmax produces one pattern. Running $h$ attention functions in parallel, each on its own projection of size $d/h$, lets different heads look for different things at about the same cost:

$$\mathrm{head}_i = \mathrm{Attention}(X W_i^Q,\; X W_i^K,\; X W_i^V), \qquad \mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_h)\,W^O$$

### Positional information

Without a mask, attention treats its input as a set: shuffle the tokens and the outputs are shuffled the same way. Order has to be supplied. The 2017 model added fixed sine and cosine vectors to the embeddings. Most current models use **rotary position embedding** (RoPE), which rotates pairs of query and key components by an angle proportional to the token's position $m$, with frequencies $\theta_i = 10000^{-2i/d}$. The dot product of two rotated vectors depends only on the difference of their angles, so the score depends on the *offset* $m - n$ and not on absolute position. The [worked version](../../llm/transformer-internals.html#position-rope) is on the internals page.

### The Transformer block

A block alternates mixing across tokens (attention) with computing on each token (feed-forward), and adds both results to a residual stream:

$$\mathbf{x} \leftarrow \mathbf{x} + \mathrm{Attn}\!\left(\mathrm{Norm}(\mathbf{x})\right), \qquad \mathbf{x} \leftarrow \mathbf{x} + \mathrm{FFN}\!\left(\mathrm{Norm}(\mathbf{x})\right)$$

```mermaid
flowchart LR
    X["Residual stream in"] --> N1["RMSNorm"]
    N1 --> ATT["Causal attention<br/>(mix tokens)"]
    ATT --> ADD1(("+"))
    X --> ADD1
    ADD1 --> N2["RMSNorm"]
    N2 --> FFN["SwiGLU or MoE<br/>(transform each token)"]
    FFN --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["Residual stream out"]
```

The skeleton has not changed since 2017. The parts have:

| Component | 2017 | Typical language model, 2026 |
|-----------|-----------------------------|---------------------|
| Normalization | LayerNorm after each addition (post-norm) | RMSNorm before each sublayer (pre-norm), which leaves the residual stream untouched and trains stably at depth |
| Positions | Sinusoids added to the embeddings | RoPE on queries and keys |
| Feed-forward | $W_2\,\mathrm{ReLU}(W_1 \mathbf{x})$, hidden size $4d$ | $W_2\left(\mathrm{SiLU}(W_1\mathbf{x}) \odot W_3\mathbf{x}\right)$, hidden size near $\tfrac{8}{3}d$, or a mixture of experts |
| Key/value heads | One per query head | Shared (GQA) or compressed (MLA) |
| Stability | Warm-up | Normalized queries and keys (QK-norm), no biases |
| Which layers attend fully | All | All in smaller models; a minority in many large ones |

In PyTorch (2.5 or later, for `enable_gqa`):

```python
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(x).view(B, T, 2, self.n_kv_heads, self.head_dim).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        # RoPE would be applied to q and k here.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))

class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, n_kv_heads)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))                        # pre-norm residual
        h = self.ffn_norm(x)
        return x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))  # SwiGLU
```

### The KV cache and head sharing

During generation the keys and values of earlier tokens never change, so they are stored rather than recomputed. For $L$ layers, $n_{kv}$ key/value heads of dimension $d_h$, $n$ tokens and $b$ bytes per number, this **KV cache** takes

$$\text{KV bytes} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot n \cdot b$$

At long context it can outgrow the weights. The usual remedy is to share: **multi-query attention** keeps one key/value head for all query heads, **grouped-query attention** (GQA) one per group, and **multi-head latent attention** (MLA, from DeepSeek-V2) one small compressed vector per token. [Attention variants](../../llm/transformer-internals.html#attention-variants) compares them to scale.

### Encoder, decoder, and encoder–decoder models

| Variant | Attention | Pretraining task | Examples | Use |
|---------|-------------------|-----------------------|----------|-------------|
| Encoder-only | Bidirectional | Fill in masked tokens | BERT, ModernBERT | Classification, embeddings, reranking |
| Decoder-only | Causal | Predict the next token | GPT, Llama, Qwen, DeepSeek | Generation; nearly all large language models |
| Encoder–decoder | Bidirectional encoder, causal decoder with **cross-attention** to it | Reconstruct corrupted spans, or paired data | T5, BART, Whisper | Translation, speech recognition |

Decoder-only models dominate because next-token prediction needs no labels, trains on every position at once, and covers any task that can be phrased as continuing a text.

## Mixture of Experts

A **mixture-of-experts** (MoE) layer replaces the feed-forward block with $E$ smaller ones and a learned **router** that sends each token to $k$ of them. Stored knowledge grows with $E$; compute per token grows with $k$.

$$\mathbf{g}(\mathbf{x}) = \mathrm{softmax}(W_r \mathbf{x}), \qquad \mathbf{y} = \sum_{i \in \mathrm{TopK}(\mathbf{g}(\mathbf{x}),\, k)} g_i(\mathbf{x})\, E_i(\mathbf{x})$$

(Designs differ in whether the selected weights are renormalized and in whether the router uses a softmax or a sigmoid.)

| Model | Parameters | Active per token | Experts |
|-------|------------------|------------------|---------|
| Mixtral 8x7B (2023) | 46.7B | 12.9B | 2 of 8 |
| DeepSeek-V3 (2024) | 671B | 37B | 8 of 256, plus 1 shared |
| Qwen3-Next-80B-A3B (2025) | 80B | 3B | 10 of 512, plus 1 shared |

Left alone, a router collapses onto a few favourites, which then get all the training. The Switch Transformer added a **load-balancing loss** $\alpha E \sum_i f_i P_i$, where $f_i$ is the fraction of tokens sent to expert $i$ and $P_i$ its mean router probability. DeepSeek-V3 instead nudges a per-expert bias up or down during training. **Shared experts**, which every token visits, take care of common patterns.

MoE saves compute, not memory. All the experts must be loaded somewhere, and tokens have to be shipped to whichever device holds the ones they need. The [internals page](../../llm/transformer-internals.html#mixture-of-experts) draws the routing and lists the 2026 models.

## Vision Transformers

The **Vision Transformer** (ViT; Dosovitskiy et al., 2020) uses a standard Transformer encoder on images by cutting them into patches.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 262" role="img" aria-label="A Vision Transformer cuts an image into patches and treats each as a token">
<defs><marker id="vit" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10Z"/></marker></defs>
<rect class="w1" x="20" y="46" width="43" height="43"/>
<text x="41.5" y="73" class="t2" text-anchor="middle">1</text>
<rect class="w1" x="66" y="46" width="43" height="43"/>
<text x="87.5" y="73" class="t2" text-anchor="middle">2</text>
<rect class="w4" x="112" y="46" width="43" height="43"/>
<text x="133.5" y="73" class="t2" text-anchor="middle">3</text>
<rect class="w1" x="158" y="46" width="43" height="43"/>
<text x="179.5" y="73" class="t2" text-anchor="middle">4</text>
<rect class="w1" x="20" y="92" width="43" height="43"/>
<text x="41.5" y="119" class="t2" text-anchor="middle">5</text>
<rect class="w1" x="66" y="92" width="43" height="43"/>
<text x="87.5" y="119" class="t2" text-anchor="middle">6</text>
<rect class="w1" x="112" y="92" width="43" height="43"/>
<text x="133.5" y="119" class="t2" text-anchor="middle">7</text>
<rect class="w1" x="158" y="92" width="43" height="43"/>
<text x="179.5" y="119" class="t2" text-anchor="middle">8</text>
<rect class="w3" x="20" y="138" width="43" height="43"/>
<text x="41.5" y="165" class="t2" text-anchor="middle">9</text>
<rect class="w3" x="66" y="138" width="43" height="43"/>
<text x="87.5" y="165" class="t2" text-anchor="middle">10</text>
<rect class="w1" x="112" y="138" width="43" height="43"/>
<text x="133.5" y="165" class="t2" text-anchor="middle">11</text>
<rect class="w3" x="158" y="138" width="43" height="43"/>
<text x="179.5" y="165" class="t2" text-anchor="middle">12</text>
<rect class="w3" x="20" y="184" width="43" height="43"/>
<text x="41.5" y="211" class="t2" text-anchor="middle">13</text>
<rect class="w3" x="66" y="184" width="43" height="43"/>
<text x="87.5" y="211" class="t2" text-anchor="middle">14</text>
<rect class="w3" x="112" y="184" width="43" height="43"/>
<text x="133.5" y="211" class="t2" text-anchor="middle">15</text>
<rect class="w3" x="158" y="184" width="43" height="43"/>
<text x="179.5" y="211" class="t2" text-anchor="middle">16</text>
<text x="20" y="30" class="th">Image cut into P × P patches</text>
<text x="20" y="248" class="t2">224 px / 16 px: 14 × 14 patches</text>
<path class="edge" d="M212 136L244 136" marker-end="url(#vit)"/>
<text x="250" y="30" class="th">One token per patch</text>
<rect class="hot" x="252" y="96" width="24" height="72" rx="3"/>
<text x="264" y="188" class="t2" text-anchor="middle">cls</text>
<rect class="w1" x="286" y="96" width="24" height="72" rx="3"/>
<text x="298" y="188" class="t2" text-anchor="middle">1</text>
<rect class="w1" x="316" y="96" width="24" height="72" rx="3"/>
<text x="328" y="188" class="t2" text-anchor="middle">2</text>
<rect class="w4" x="346" y="96" width="24" height="72" rx="3"/>
<text x="358" y="188" class="t2" text-anchor="middle">3</text>
<rect class="w1" x="376" y="96" width="24" height="72" rx="3"/>
<text x="388" y="188" class="t2" text-anchor="middle">4</text>
<rect class="w1" x="406" y="96" width="24" height="72" rx="3"/>
<text x="418" y="188" class="t2" text-anchor="middle">5</text>
<text x="444" y="138" text-anchor="middle">…</text>
<rect class="w3" x="460" y="96" width="24" height="72" rx="3"/>
<text x="472" y="188" class="t2" text-anchor="middle">16</text>
<text x="250" y="210" class="t2">linear map of 16 × 16 × 3 = 768 pixel</text>
<text x="250" y="227" class="t2">values to width d, plus a learned</text>
<text x="250" y="244" class="t2">position embedding</text>
<path class="edge" d="M494 136L524 136" marker-end="url(#vit)"/>
<rect class="box" x="528" y="76" width="92" height="120" rx="6"/>
<text x="574" y="124" text-anchor="middle">Transformer</text>
<text x="574" y="142" text-anchor="middle">encoder</text>
<text x="574" y="162" class="t2" text-anchor="middle">× 12</text>
<path class="edge" d="M620 104L650 104" marker-end="url(#vit)"/>
<text x="655" y="101" class="t2">cls: class</text>
<path class="edge" d="M620 166L650 166" marker-end="url(#vit)"/>
<text x="655" y="163" class="t2">patches:</text>
<text x="655" y="179" class="t2">masks,</text>
<text x="655" y="195" class="t2">depth</text>
</svg>
<figcaption>A Vision Transformer sees a sequence. Patch 5 sits directly below patch 1, but nothing in the architecture says so: the model has to learn that from the position embeddings. ViT-B/16 on a 224-pixel image uses 196 patch tokens plus one class token.</figcaption>
</figure>

An $H \times W$ image in $P \times P$ patches gives $N = HW/P^2$ tokens. Halving the patch size gives four times the tokens and sixteen times the attention cost.

**Compared with a CNN**, a ViT has a global view from the first layer but no built-in locality or translation equivariance. On ImageNet alone it needs heavy augmentation or distillation (DeiT) to keep up. Given hundreds of millions of images it overtakes. The [Swin Transformer](https://arxiv.org/abs/2103.14030) goes halfway back: it attends within shifted local windows and builds a CNN-like pyramid, which suits detection and segmentation.

**Pretraining without labels.** Most general-purpose vision backbones are now self-supervised. **MAE** hides 75% of the patches and reconstructs them. The **DINO** line trains a student to match a slowly moving average of itself across different crops. DINOv2 (2023) gave features good enough to use frozen, and [DINOv3](https://arxiv.org/abs/2508.10104) (2025) scaled the recipe to a 7-billion-parameter ViT. Segmentation, depth and retrieval then need only a light head on top.

Transformers on patch tokens have also replaced the U-Net in most image and video generators; see [Generative Models](generative-models.html).

## Contrastive Image–Text Models and Multimodal LLMs

### CLIP

**CLIP** (Radford et al., 2021) trains an image encoder and a text encoder so that an image and its caption land close together in one shared space. It learned from 400 million image–text pairs. The training task is a matching game: given a batch of $N$ images and their $N$ captions, find which goes with which.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 284" role="img" aria-label="Similarity matrix between five images and five captions, before and after the temperature softmax">
<text x="96" y="22" class="th">Cosine similarity</text>
<rect class="box" x="96" y="40" width="55" height="35"/>
<rect class="f1" x="96" y="40" width="55" height="35" fill-opacity="0.61"/>
<text x="124" y="62" class="th" text-anchor="middle">0.31</text>
<rect class="box" x="154" y="40" width="55" height="35"/>
<rect class="f1" x="154" y="40" width="55" height="35" fill-opacity="0.23"/>
<text x="182" y="62" text-anchor="middle">0.18</text>
<rect class="box" x="212" y="40" width="55" height="35"/>
<rect class="f1" x="212" y="40" width="55" height="35" fill-opacity="0.17"/>
<text x="240" y="62" text-anchor="middle">0.16</text>
<rect class="box" x="270" y="40" width="55" height="35"/>
<rect class="f1" x="270" y="40" width="55" height="35" fill-opacity="0.14"/>
<text x="298" y="62" text-anchor="middle">0.15</text>
<rect class="box" x="328" y="40" width="55" height="35"/>
<rect class="f1" x="328" y="40" width="55" height="35" fill-opacity="0.26"/>
<text x="356" y="62" text-anchor="middle">0.19</text>
<text x="88" y="62" class="t2" text-anchor="end">dog</text>
<rect class="box" x="96" y="78" width="55" height="35"/>
<rect class="f1" x="96" y="78" width="55" height="35" fill-opacity="0.20"/>
<text x="124" y="100" text-anchor="middle">0.17</text>
<rect class="box" x="154" y="78" width="55" height="35"/>
<rect class="f1" x="154" y="78" width="55" height="35" fill-opacity="0.66"/>
<text x="182" y="100" class="th" text-anchor="middle">0.33</text>
<rect class="box" x="212" y="78" width="55" height="35"/>
<rect class="f1" x="212" y="78" width="55" height="35" fill-opacity="0.12"/>
<text x="240" y="100" text-anchor="middle">0.14</text>
<rect class="box" x="270" y="78" width="55" height="35"/>
<rect class="f1" x="270" y="78" width="55" height="35" fill-opacity="0.23"/>
<text x="298" y="100" text-anchor="middle">0.18</text>
<rect class="box" x="328" y="78" width="55" height="35"/>
<rect class="f1" x="328" y="78" width="55" height="35" fill-opacity="0.35"/>
<text x="356" y="100" text-anchor="middle">0.22</text>
<text x="88" y="100" class="t2" text-anchor="end">bicycle</text>
<rect class="box" x="96" y="116" width="55" height="35"/>
<rect class="f1" x="96" y="116" width="55" height="35" fill-opacity="0.14"/>
<text x="124" y="138" text-anchor="middle">0.15</text>
<rect class="box" x="154" y="116" width="55" height="35"/>
<rect class="f1" x="154" y="116" width="55" height="35" fill-opacity="0.09"/>
<text x="182" y="138" text-anchor="middle">0.13</text>
<rect class="box" x="212" y="116" width="55" height="35"/>
<rect class="f1" x="212" y="116" width="55" height="35" fill-opacity="0.58"/>
<text x="240" y="138" class="th" text-anchor="middle">0.30</text>
<rect class="box" x="270" y="116" width="55" height="35"/>
<rect class="f1" x="270" y="116" width="55" height="35" fill-opacity="0.06"/>
<text x="298" y="138" text-anchor="middle">0.12</text>
<rect class="box" x="328" y="116" width="55" height="35"/>
<rect class="f1" x="328" y="116" width="55" height="35" fill-opacity="0.12"/>
<text x="356" y="138" text-anchor="middle">0.14</text>
<text x="88" y="138" class="t2" text-anchor="end">soup</text>
<rect class="box" x="96" y="154" width="55" height="35"/>
<rect class="f1" x="96" y="154" width="55" height="35" fill-opacity="0.17"/>
<text x="124" y="176" text-anchor="middle">0.16</text>
<rect class="box" x="154" y="154" width="55" height="35"/>
<rect class="f1" x="154" y="154" width="55" height="35" fill-opacity="0.26"/>
<text x="182" y="176" text-anchor="middle">0.19</text>
<rect class="box" x="212" y="154" width="55" height="35"/>
<rect class="f1" x="212" y="154" width="55" height="35" fill-opacity="0.09"/>
<text x="240" y="176" text-anchor="middle">0.13</text>
<rect class="box" x="270" y="154" width="55" height="35"/>
<rect class="f1" x="270" y="154" width="55" height="35" fill-opacity="0.69"/>
<text x="298" y="176" class="th" text-anchor="middle">0.34</text>
<rect class="box" x="328" y="154" width="55" height="35"/>
<rect class="f1" x="328" y="154" width="55" height="35" fill-opacity="0.29"/>
<text x="356" y="176" text-anchor="middle">0.20</text>
<text x="88" y="176" class="t2" text-anchor="end">tower</text>
<rect class="box" x="96" y="192" width="55" height="35"/>
<rect class="f1" x="96" y="192" width="55" height="35" fill-opacity="0.29"/>
<text x="124" y="214" text-anchor="middle">0.20</text>
<rect class="box" x="154" y="192" width="55" height="35"/>
<rect class="f1" x="154" y="192" width="55" height="35" fill-opacity="0.40"/>
<text x="182" y="214" text-anchor="middle">0.24</text>
<rect class="box" x="212" y="192" width="55" height="35"/>
<rect class="f1" x="212" y="192" width="55" height="35" fill-opacity="0.14"/>
<text x="240" y="214" text-anchor="middle">0.15</text>
<rect class="box" x="270" y="192" width="55" height="35"/>
<rect class="f1" x="270" y="192" width="55" height="35" fill-opacity="0.32"/>
<text x="298" y="214" text-anchor="middle">0.21</text>
<rect class="box" x="328" y="192" width="55" height="35"/>
<rect class="f1" x="328" y="192" width="55" height="35" fill-opacity="0.55"/>
<text x="356" y="214" class="th" text-anchor="middle">0.29</text>
<text x="88" y="214" class="t2" text-anchor="end">road</text>
<text x="125" y="248" class="t2" text-anchor="middle">“dog”</text>
<text x="183" y="248" class="t2" text-anchor="middle">“bicycle”</text>
<text x="241" y="248" class="t2" text-anchor="middle">“soup”</text>
<text x="299" y="248" class="t2" text-anchor="middle">“tower”</text>
<text x="357" y="248" class="t2" text-anchor="middle">“road”</text>
<text x="422" y="22" class="th">Row softmax, τ = 0.02</text>
<rect class="box" x="422" y="40" width="55" height="35"/>
<rect class="f1" x="422" y="40" width="55" height="35" fill-opacity="0.75"/>
<text x="450" y="62" class="th" text-anchor="middle">1.00</text>
<rect class="box" x="480" y="40" width="55" height="35"/>
<rect class="f1" x="480" y="40" width="55" height="35" fill-opacity="0.00"/>
<text x="508" y="62" text-anchor="middle">0.00</text>
<rect class="box" x="538" y="40" width="55" height="35"/>
<rect class="f1" x="538" y="40" width="55" height="35" fill-opacity="0.00"/>
<text x="566" y="62" text-anchor="middle">0.00</text>
<rect class="box" x="596" y="40" width="55" height="35"/>
<rect class="f1" x="596" y="40" width="55" height="35" fill-opacity="0.00"/>
<text x="624" y="62" text-anchor="middle">0.00</text>
<rect class="box" x="654" y="40" width="55" height="35"/>
<rect class="f1" x="654" y="40" width="55" height="35" fill-opacity="0.00"/>
<text x="682" y="62" text-anchor="middle">0.00</text>
<rect class="box" x="422" y="78" width="55" height="35"/>
<rect class="f1" x="422" y="78" width="55" height="35" fill-opacity="0.00"/>
<text x="450" y="100" text-anchor="middle">0.00</text>
<rect class="box" x="480" y="78" width="55" height="35"/>
<rect class="f1" x="480" y="78" width="55" height="35" fill-opacity="0.75"/>
<text x="508" y="100" class="th" text-anchor="middle">0.99</text>
<rect class="box" x="538" y="78" width="55" height="35"/>
<rect class="f1" x="538" y="78" width="55" height="35" fill-opacity="0.00"/>
<text x="566" y="100" text-anchor="middle">0.00</text>
<rect class="box" x="596" y="78" width="55" height="35"/>
<rect class="f1" x="596" y="78" width="55" height="35" fill-opacity="0.00"/>
<text x="624" y="100" text-anchor="middle">0.00</text>
<rect class="box" x="654" y="78" width="55" height="35"/>
<rect class="f1" x="654" y="78" width="55" height="35" fill-opacity="0.00"/>
<text x="682" y="100" text-anchor="middle">0.00</text>
<rect class="box" x="422" y="116" width="55" height="35"/>
<rect class="f1" x="422" y="116" width="55" height="35" fill-opacity="0.00"/>
<text x="450" y="138" text-anchor="middle">0.00</text>
<rect class="box" x="480" y="116" width="55" height="35"/>
<rect class="f1" x="480" y="116" width="55" height="35" fill-opacity="0.00"/>
<text x="508" y="138" text-anchor="middle">0.00</text>
<rect class="box" x="538" y="116" width="55" height="35"/>
<rect class="f1" x="538" y="116" width="55" height="35" fill-opacity="0.75"/>
<text x="566" y="138" class="th" text-anchor="middle">1.00</text>
<rect class="box" x="596" y="116" width="55" height="35"/>
<rect class="f1" x="596" y="116" width="55" height="35" fill-opacity="0.00"/>
<text x="624" y="138" text-anchor="middle">0.00</text>
<rect class="box" x="654" y="116" width="55" height="35"/>
<rect class="f1" x="654" y="116" width="55" height="35" fill-opacity="0.00"/>
<text x="682" y="138" text-anchor="middle">0.00</text>
<rect class="box" x="422" y="154" width="55" height="35"/>
<rect class="f1" x="422" y="154" width="55" height="35" fill-opacity="0.00"/>
<text x="450" y="176" text-anchor="middle">0.00</text>
<rect class="box" x="480" y="154" width="55" height="35"/>
<rect class="f1" x="480" y="154" width="55" height="35" fill-opacity="0.00"/>
<text x="508" y="176" text-anchor="middle">0.00</text>
<rect class="box" x="538" y="154" width="55" height="35"/>
<rect class="f1" x="538" y="154" width="55" height="35" fill-opacity="0.00"/>
<text x="566" y="176" text-anchor="middle">0.00</text>
<rect class="box" x="596" y="154" width="55" height="35"/>
<rect class="f1" x="596" y="154" width="55" height="35" fill-opacity="0.75"/>
<text x="624" y="176" class="th" text-anchor="middle">1.00</text>
<rect class="box" x="654" y="154" width="55" height="35"/>
<rect class="f1" x="654" y="154" width="55" height="35" fill-opacity="0.00"/>
<text x="682" y="176" text-anchor="middle">0.00</text>
<rect class="box" x="422" y="192" width="55" height="35"/>
<rect class="f1" x="422" y="192" width="55" height="35" fill-opacity="0.01"/>
<text x="450" y="214" text-anchor="middle">0.01</text>
<rect class="box" x="480" y="192" width="55" height="35"/>
<rect class="f1" x="480" y="192" width="55" height="35" fill-opacity="0.06"/>
<text x="508" y="214" text-anchor="middle">0.07</text>
<rect class="box" x="538" y="192" width="55" height="35"/>
<rect class="f1" x="538" y="192" width="55" height="35" fill-opacity="0.00"/>
<text x="566" y="214" text-anchor="middle">0.00</text>
<rect class="box" x="596" y="192" width="55" height="35"/>
<rect class="f1" x="596" y="192" width="55" height="35" fill-opacity="0.01"/>
<text x="624" y="214" text-anchor="middle">0.02</text>
<rect class="box" x="654" y="192" width="55" height="35"/>
<rect class="f1" x="654" y="192" width="55" height="35" fill-opacity="0.67"/>
<text x="682" y="214" class="th" text-anchor="middle">0.90</text>
<text x="451" y="248" class="t2" text-anchor="middle">“dog”</text>
<text x="509" y="248" class="t2" text-anchor="middle">“bicycle”</text>
<text x="567" y="248" class="t2" text-anchor="middle">“soup”</text>
<text x="625" y="248" class="t2" text-anchor="middle">“tower”</text>
<text x="683" y="248" class="t2" text-anchor="middle">“road”</text>
<text x="96" y="272" class="t2">columns: captions; rows: images; positives on the diagonal</text>
</svg>
<figcaption>Illustrative similarities for a batch of five pairs. Matching pairs score only about 0.1 higher than the rest, which is typical: cosine similarities from CLIP models occupy a narrow band. Dividing by a small temperature turns those small gaps into confident probabilities. The loss is the average of −log of the diagonal, over rows and over columns.</figcaption>
</figure>

With similarities $s_{ij} = \mathbf{u}_i^{\top}\mathbf{v}_j$ and a learned temperature $\tau$, the loss is a cross-entropy whose correct class is the diagonal, averaged over both directions:

$$\mathcal{L}_{i \to t} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(s_{ii}/\tau)}{\sum_{j=1}^{N}\exp(s_{ij}/\tau)}, \qquad \mathcal{L} = \tfrac{1}{2}\left(\mathcal{L}_{i \to t} + \mathcal{L}_{t \to i}\right)$$

**SigLIP** (Zhai et al., 2023) asks a yes/no question about every pair instead, with $z_{ij} = 1$ on the diagonal and $-1$ elsewhere, and a learned scale $t$ and bias $b$:

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{N} \log \sigma\!\left(z_{ij}\,(t\, s_{ij} + b)\right)$$

There is no normalization over the batch, so devices need not share one softmax, and small batches work better. SigLIP encoders serve as the eyes of many open multimodal models.

The shared space has three uses. **Zero-shot classification:** embed "a photo of a {label}" for each label and pick the nearest. **Search:** find images by text, or the reverse. **Conditioning:** CLIP text encoders steered Stable Diffusion 1.x, 2.x and SDXL, though newer generators prefer T5 or full language models, which understand word order better.

### Multimodal LLMs

The common open design, from LLaVA (2023), is short: a pretrained vision encoder turns the image into patch features, a small MLP (the **projector**) maps them to the language model's embedding size, and the language model reads them as if they were words.

```mermaid
flowchart LR
    I["Image"] --> VE["Vision encoder<br/>(SigLIP or other ViT)"]
    VE --> PR["Projector<br/>(small MLP)"]
    PR --> LLM["Decoder-only LLM"]
    T["Text prompt"] --> EMB["Token embeddings"]
    EMB --> LLM
    LLM --> OUT["Text output"]
```

The cost is context: at one token per $28 \times 28$ pixels, a $1120 \times 1120$ screenshot takes 1,600 tokens. Flamingo (2022) avoided this by injecting image features through extra cross-attention layers. Other models are trained on several modalities from the start instead of attaching an encoder afterwards.

## Beyond Transformers: Subquadratic Sequence Models

Attention costs $O(n^2)$ to train on a sequence of length $n$, and in generation every new token reads a cache that keeps growing. The alternatives give each layer a state of fixed size.

<figure class="fig">
<svg viewBox="0 0 720 330" role="img" aria-label="Inference memory per sequence against context length for a transformer and a state-space model">
<path class="grid" d="M70 280L670 280"/>
<text x="63" y="284" class="t2" text-anchor="end">4 MiB</text>
<path class="grid" d="M70 228.6L670 228.6"/>
<text x="63" y="232.6" class="t2" text-anchor="end">32 MiB</text>
<path class="grid" d="M70 194.3L670 194.3"/>
<text x="63" y="198.3" class="t2" text-anchor="end">128 MiB</text>
<path class="grid" d="M70 142.9L670 142.9"/>
<text x="63" y="146.9" class="t2" text-anchor="end">1 GiB</text>
<path class="grid" d="M70 74.3L670 74.3"/>
<text x="63" y="78.3" class="t2" text-anchor="end">16 GiB</text>
<text x="70" y="297" class="t2" text-anchor="middle">64</text>
<text x="170" y="297" class="t2" text-anchor="middle">256</text>
<text x="270" y="297" class="t2" text-anchor="middle">1K</text>
<text x="370" y="297" class="t2" text-anchor="middle">4K</text>
<text x="470" y="297" class="t2" text-anchor="middle">16K</text>
<text x="570" y="297" class="t2" text-anchor="middle">64K</text>
<text x="670" y="297" class="t2" text-anchor="middle">256K</text>
<path class="axis" d="M70 40V280H670"/>
<text x="370" y="317" class="t2" text-anchor="middle">tokens of context</text>
<path class="s1" d="M70 262.9L620 74.3"/>
<path class="s2" d="M70 194.3L670 194.3"/>
<circle class="f1" cx="270" cy="194.3" r="5"/>
<text x="282" y="212.3">equal at 1,024 tokens</text>
<text x="416.8" y="132.5" text-anchor="end">KV cache, Llama 3.1 8B: 128 KiB per token</text>
<text x="670" y="184.3" text-anchor="end">recurrent state, Mamba-2 7B: 128 MiB, always</text>
<circle class="f1" cx="620" cy="74.3" r="5"/>
<text x="610" y="68.3" text-anchor="end">16 GiB at the full 131,072 tokens</text>
<text x="70" y="24" class="t2">memory per sequence, 16-bit</text>
</svg>
<figcaption>Memory one conversation needs at inference, from the published configurations of Llama 3.1 8B and Codestral Mamba 7B. The recurrent state is not small; it is constant. Below about a thousand tokens the KV cache is the cheaper of the two, and at 131,072 tokens it is 128 times larger.</figcaption>
</figure>

| Mixer | Training or prompt processing | Each generated token | State |
|-------|---------------------------|---------------------|-----------------|
| Full attention | $O(n^2 d)$ | $O(n d)$ | $O(nd)$ |
| Sliding window of $w$ | $O(n w d)$ | $O(w d)$ | $O(wd)$ |
| Linear attention, per head of size $d_h$ | $O(n d_h^2)$ | $O(d_h^2)$ | $O(d_h^2)$ |
| State space, state size $N$ | $O(n d N)$ | $O(d N)$ | $O(dN)$ |
| Classical RNN | $O(n d^2)$, sequential | $O(d^2)$ | $O(d)$ |

### FlashAttention: exact attention, IO-aware

Before replacing attention it is worth running it well. On a GPU the bottleneck was never the arithmetic but writing the $n \times n$ score matrix out to main memory and reading it back. **FlashAttention** ([Dao et al., 2022](https://arxiv.org/abs/2205.14135)) computes the same result in tiles that fit in on-chip memory, keeping a running softmax, and never stores the matrix. Compute stays $O(n^2 d)$; extra memory falls from $O(n^2)$ to $O(n)$. PyTorch's `F.scaled_dot_product_attention` uses kernels of this kind automatically.

Later versions track the hardware: version 3 targets NVIDIA's Hopper GPUs and FP8, and [FlashAttention-4](https://arxiv.org/abs/2603.05451) (March 2026) addresses Blackwell, where matrix throughput doubled but the units that compute the softmax did not keep pace.

### State-space models: S4 and Mamba

A linear **state-space model** (SSM) passes an input signal $u(t)$ through a hidden state $\mathbf{h}(t) \in \mathbb{R}^N$:

$$\mathbf{h}'(t) = A\,\mathbf{h}(t) + B\,u(t), \qquad y(t) = C\,\mathbf{h}(t)$$

Sampling it with step $\Delta$ gives an RNN without the nonlinearity:

$$\mathbf{h}_t = \bar{A}\,\mathbf{h}_{t-1} + \bar{B}\,u_t, \qquad y_t = C\,\mathbf{h}_t, \qquad \bar{A} = e^{\Delta A}$$

Being linear is what makes it fast. Unrolled, $y$ is a convolution of $u$ with the fixed kernel $(C\bar{B},\, C\bar{A}\bar{B},\, C\bar{A}^2\bar{B}, \ldots)$, so the model can be *trained* as one long parallel convolution and *run* as a recurrence with constant memory. **S4** (Gu et al., 2021) chose the matrix $A$ so that the state keeps a compressed history of the input.

A fixed kernel treats every token alike. It cannot decide that a name is worth remembering and a comma is not. **Mamba** (Gu & Dao, 2023) computes $\Delta$, $B$ and $C$ from the current input, so the model chooses what to store. That rules out the convolution, and a parallel scan takes its place. **Mamba-2** (Dao & Gu, 2024) simplifies $A$ to a scalar per head and shows that the layer is then a form of linear attention, computable mostly with matrix products. [Mamba-3](https://arxiv.org/abs/2603.15569) (March 2026) returns to a richer, complex-valued state and optimizes for generation speed over training speed.

### Linear attention and the delta rule

Drop the softmax and the order of multiplication becomes free. $(QK^\top)V$ needs an $n \times n$ matrix; $Q(K^\top V)$ does not. With a feature map $\phi$ in place of the exponential:

$$\mathbf{o}_i = \frac{\phi(\mathbf{q}_i)^{\top}\sum_{j \le i}\phi(\mathbf{k}_j)\,\mathbf{v}_j^{\top}}{\phi(\mathbf{q}_i)^{\top}\sum_{j \le i}\phi(\mathbf{k}_j)}$$

The running sum is a matrix-valued state, $S_t = S_{t-1} + \mathbf{v}_t \mathbf{k}_t^{\top}$, so causal linear attention *is* an RNN. Think of $S$ as a lookup table: $S\mathbf{k}$ reads out what is stored under $\mathbf{k}$. Plain addition makes it a poor one. Store $\mathbf{v}$ under a unit key and later store $\mathbf{v}'$ under the same key, and reading gives $\mathbf{v} + \mathbf{v}'$. The **delta rule** erases before it writes:

$$S_t = \alpha_t\, S_{t-1}\left(I - \beta_t\, \mathbf{k}_t \mathbf{k}_t^{\top}\right) + \beta_t\, \mathbf{v}_t \mathbf{k}_t^{\top}, \qquad \mathbf{o}_t = S_t\, \mathbf{q}_t$$

With $\alpha_t = \beta_t = 1$ the same two writes now read back $\mathbf{v}'$. The gate $\alpha_t$ also lets old content fade. This is **Gated DeltaNet** (Yang et al., 2024). RetNet and RWKV belong to the same family, with different gates.

### Hybrid architectures

A state of fixed size cannot hold an arbitrarily long text exactly. Pure SSMs and linear-attention models are therefore weaker at copying a string or finding one fact in a long document, tasks where attention simply looks it up. The two fail in opposite ways, so production models combine them: mostly linear layers for cheap bulk processing, and a full-attention layer every few layers for exact recall.

```mermaid
flowchart LR
    IN["Embeddings"] --> L1["Gated DeltaNet<br/>+ MoE"]
    subgraph Rep["Repeated 12 times in Qwen3-Next"]
      L1 --> L2["Gated DeltaNet<br/>+ MoE"]
      L2 --> L3["Gated DeltaNet<br/>+ MoE"]
      L3 --> L4["Full attention<br/>+ MoE"]
    end
    L4 --> OUT["Output head"]
```

Jamba (AI21, 2024) and NVIDIA's Nemotron-H showed that this works at scale with Mamba layers, and Qwen3-Next (2025) with DeltaNet layers. By late 2026 hybrids are common among the largest open models; the [current list](../../llm/transformer-internals.html#what-large-open-models-look-like-in-late-2026) gives layer counts.

### Sparse and local attention

The other route keeps the softmax and restricts which pairs interact. **Sliding-window** attention limits each token to the last $w$; information from further back can still arrive through the layers. Longformer and BigBird added a few global tokens. Many current models interleave windowed and full layers, as Gemma 2 and 3 do, and DeepSeek's recent models pick the tokens to attend to by content. See [Looking at fewer tokens](../../llm/transformer-internals.html#looking-at-fewer-tokens).

## Choosing an Architecture

| Situation | Usual choice |
|-----------|--------------|
| Tabular data | Not a neural network at first: [gradient-boosted trees](core-ml-algorithms.html#gradient-boosting) |
| Images, with little data or a tight latency or power budget | CNN (ResNet, EfficientNet, ConvNeXt), pretrained if possible |
| Images, general-purpose features | Pretrained ViT: DINOv2/v3 for dense tasks, SigLIP when text matters |
| Text generation and reasoning | Decoder-only Transformer, dense or MoE |
| Text classification, embeddings, reranking | Encoder-only Transformer, or embeddings from a decoder |
| Very long contexts, high throughput | Hybrid of linear and full attention |
| Image–text search, zero-shot labels | CLIP or SigLIP |
| Questions about images | Vision encoder, projector and LLM |
| Streaming signals on tiny devices | GRU, LSTM or a small SSM |

## See also

- [Deep Learning Theory](deep-learning-theory.html): backpropagation, initialization, normalization and generalization
- [Inside the Transformer](../../llm/transformer-internals.html): attention by hand, parameter and compute accounting, current models
- [Loss Functions](loss-functions.html): what these networks are trained to minimize
- [Fine-Tuning & Transfer Learning](fine-tuning.html): adapting a pretrained network
- [Generative Models](generative-models.html): diffusion transformers, VAEs and autoregressive generation
