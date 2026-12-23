---
layout: docs
title: "AI: ML & Deep Learning"
description: "How the machine-learning and deep-learning pages fit together, how to choose between the two, and where each concept is covered."
permalink: /docs/technology/ai/architectures.html
---

Every learning algorithm fits a function to data, and every one of them brings an assumption about what that function looks like. The assumption matters more than the fitting procedure. This page orients you among the site's machine-learning pages: what each family assumes, when a neural network is worth the trouble, and where to read about each idea.

<figure class="fig">
<svg viewBox="0 0 720 590" role="img" aria-label="Decision regions of four models trained on the same two-class data">
<text x="70" y="20" class="th">Logistic regression</text>
<text x="320" y="20" text-anchor="end">87%</text>
<mask id="lrm0"><rect x="70" y="30" width="250" height="250" fill="white"/><path d="M70 190.9H73L73 189.4H70ZM70 189.4H73L84.7 186.2H70ZM70 186.2H84.7L96.4 183.1H70ZM70 183.1H96.4L108 180.0H70ZM70 180.0H108L119.7 176.9H70ZM70 176.9H119.7L131.4 173.8H70ZM70 173.8H131.4L143.1 170.6H70ZM70 170.6H143.1L154.7 167.5H70ZM70 167.5H154.7L166.4 164.4H70ZM70 164.4H166.4L178.1 161.2H70ZM70 161.2H178.1L189.8 158.1H70ZM70 158.1H189.8L201.5 155.0H70ZM70 155.0H201.5L213.1 151.9H70ZM70 151.9H213.1L224.8 148.8H70ZM70 148.8H224.8L236.5 145.6H70ZM70 145.6H236.5L248.2 142.5H70ZM70 142.5H248.2L259.8 139.4H70ZM70 139.4H259.8L271.5 136.2H70ZM70 136.2H271.5L283.2 133.1H70ZM70 133.1H283.2L294.9 130.0H70ZM70 130.0H294.9L306.6 126.9H70ZM70 126.9H306.6L318.2 123.7H70ZM70 123.8H318.2L320 120.6H70ZM70 120.6H320L320 30.0H70Z" fill="black"/></mask>
<rect class="f1" x="70" y="30" width="250" height="250" fill-opacity="0.18" mask="url(#lrm0)"/>
<path class="f2" fill-opacity="0.2" d="M70 190.9H73L73 189.4H70ZM70 189.4H73L84.7 186.2H70ZM70 186.2H84.7L96.4 183.1H70ZM70 183.1H96.4L108 180.0H70ZM70 180.0H108L119.7 176.9H70ZM70 176.9H119.7L131.4 173.8H70ZM70 173.8H131.4L143.1 170.6H70ZM70 170.6H143.1L154.7 167.5H70ZM70 167.5H154.7L166.4 164.4H70ZM70 164.4H166.4L178.1 161.2H70ZM70 161.2H178.1L189.8 158.1H70ZM70 158.1H189.8L201.5 155.0H70ZM70 155.0H201.5L213.1 151.9H70ZM70 151.9H213.1L224.8 148.8H70ZM70 148.8H224.8L236.5 145.6H70ZM70 145.6H236.5L248.2 142.5H70ZM70 142.5H248.2L259.8 139.4H70ZM70 139.4H259.8L271.5 136.2H70ZM70 136.2H271.5L283.2 133.1H70ZM70 133.1H283.2L294.9 130.0H70ZM70 130.0H294.9L306.6 126.9H70ZM70 126.9H306.6L318.2 123.7H70ZM70 123.8H318.2L320 120.6H70ZM70 120.6H320L320 30.0H70Z"/>
<circle class="f1" cx="280.1" cy="161.9" r="2.9"/>
<rect class="f2" x="117.5" y="144.2" width="5.2" height="5.2"/>
<circle class="f1" cx="214.9" cy="200.3" r="2.9"/>
<rect class="f2" x="191.3" y="127.0" width="5.2" height="5.2"/>
<circle class="f1" cx="143.6" cy="125.5" r="2.9"/>
<rect class="f2" x="195.0" y="121.8" width="5.2" height="5.2"/>
<circle class="f1" cx="219.9" cy="182.5" r="2.9"/>
<rect class="f2" x="193.1" y="166.0" width="5.2" height="5.2"/>
<circle class="f1" cx="159.6" cy="140.8" r="2.9"/>
<rect class="f2" x="97.1" y="170.7" width="5.2" height="5.2"/>
<circle class="f1" cx="254.3" cy="171.7" r="2.9"/>
<rect class="f2" x="234.4" y="132.6" width="5.2" height="5.2"/>
<circle class="f1" cx="202.0" cy="166.9" r="2.9"/>
<rect class="f2" x="86.6" y="170.1" width="5.2" height="5.2"/>
<circle class="f1" cx="286.0" cy="153.1" r="2.9"/>
<rect class="f2" x="118.8" y="133.8" width="5.2" height="5.2"/>
<circle class="f1" cx="194.6" cy="192.0" r="2.9"/>
<rect class="f2" x="165.6" y="82.1" width="5.2" height="5.2"/>
<circle class="f1" cx="259.0" cy="209.2" r="2.9"/>
<rect class="f2" x="209.5" y="138.0" width="5.2" height="5.2"/>
<circle class="f1" cx="230.4" cy="227.2" r="2.9"/>
<rect class="f2" x="195.0" y="121.0" width="5.2" height="5.2"/>
<circle class="f1" cx="299.2" cy="175.1" r="2.9"/>
<rect class="f2" x="230.7" y="145.6" width="5.2" height="5.2"/>
<circle class="f1" cx="250.9" cy="194.6" r="2.9"/>
<rect class="f2" x="125.9" y="121.7" width="5.2" height="5.2"/>
<circle class="f1" cx="189.7" cy="176.2" r="2.9"/>
<rect class="f2" x="116.2" y="149.6" width="5.2" height="5.2"/>
<circle class="f1" cx="282.6" cy="174.6" r="2.9"/>
<rect class="f2" x="223.6" y="165.4" width="5.2" height="5.2"/>
<circle class="f1" cx="298.8" cy="191.5" r="2.9"/>
<rect class="f2" x="239.5" y="151.3" width="5.2" height="5.2"/>
<circle class="f1" cx="224.6" cy="187.3" r="2.9"/>
<rect class="f2" x="146.3" y="105.6" width="5.2" height="5.2"/>
<circle class="f1" cx="186.8" cy="206.6" r="2.9"/>
<rect class="f2" x="179.3" y="101.5" width="5.2" height="5.2"/>
<circle class="f1" cx="274.3" cy="188.8" r="2.9"/>
<rect class="f2" x="190.6" y="122.4" width="5.2" height="5.2"/>
<circle class="f1" cx="179.5" cy="161.9" r="2.9"/>
<rect class="f2" x="121.1" y="125.6" width="5.2" height="5.2"/>
<circle class="f1" cx="215.5" cy="184.5" r="2.9"/>
<rect class="f2" x="115.1" y="123.1" width="5.2" height="5.2"/>
<circle class="f1" cx="178.2" cy="197.7" r="2.9"/>
<rect class="f2" x="185.8" y="107.1" width="5.2" height="5.2"/>
<circle class="f1" cx="278.1" cy="187.4" r="2.9"/>
<rect class="f2" x="139.5" y="104.2" width="5.2" height="5.2"/>
<circle class="f1" cx="223.3" cy="206.2" r="2.9"/>
<rect class="f2" x="203.1" y="122.2" width="5.2" height="5.2"/>
<circle class="f1" cx="167.5" cy="130.2" r="2.9"/>
<rect class="f2" x="111.6" y="138.4" width="5.2" height="5.2"/>
<circle class="f1" cx="176.1" cy="160.2" r="2.9"/>
<rect class="f2" x="105.2" y="132.6" width="5.2" height="5.2"/>
<circle class="f1" cx="197.2" cy="189.7" r="2.9"/>
<rect class="f2" x="113.8" y="168.5" width="5.2" height="5.2"/>
<circle class="f1" cx="184.7" cy="183.9" r="2.9"/>
<rect class="f2" x="100.1" y="146.8" width="5.2" height="5.2"/>
<circle class="f1" cx="220.6" cy="179.2" r="2.9"/>
<rect class="f2" x="215.9" y="126.8" width="5.2" height="5.2"/>
<circle class="f1" cx="264.8" cy="183.3" r="2.9"/>
<rect class="f2" x="126.5" y="118.2" width="5.2" height="5.2"/>
<circle class="f1" cx="246.4" cy="175.9" r="2.9"/>
<rect class="f2" x="167.7" y="105.0" width="5.2" height="5.2"/>
<circle class="f1" cx="179.5" cy="209.0" r="2.9"/>
<rect class="f2" x="141.0" y="115.7" width="5.2" height="5.2"/>
<circle class="f1" cx="163.6" cy="159.1" r="2.9"/>
<rect class="f2" x="113.5" y="106.0" width="5.2" height="5.2"/>
<circle class="f1" cx="243.3" cy="207.6" r="2.9"/>
<rect class="f2" x="174.0" y="108.2" width="5.2" height="5.2"/>
<circle class="f1" cx="286.0" cy="183.8" r="2.9"/>
<rect class="f2" x="193.5" y="119.0" width="5.2" height="5.2"/>
<circle class="f1" cx="191.9" cy="183.3" r="2.9"/>
<rect class="f2" x="110.1" y="139.7" width="5.2" height="5.2"/>
<circle class="f1" cx="195.3" cy="191.7" r="2.9"/>
<rect class="f2" x="133.5" y="121.5" width="5.2" height="5.2"/>
<circle class="f1" cx="259.7" cy="171.9" r="2.9"/>
<rect class="f2" x="97.1" y="170.9" width="5.2" height="5.2"/>
<circle class="f1" cx="275.5" cy="158.4" r="2.9"/>
<rect class="f2" x="112.8" y="129.4" width="5.2" height="5.2"/>
<circle class="f1" cx="261.3" cy="168.1" r="2.9"/>
<rect class="f2" x="183.9" y="155.7" width="5.2" height="5.2"/>
<circle class="f1" cx="290.2" cy="175.4" r="2.9"/>
<rect class="f2" x="112.2" y="133.5" width="5.2" height="5.2"/>
<circle class="f1" cx="229.3" cy="192.2" r="2.9"/>
<rect class="f2" x="151.7" y="121.8" width="5.2" height="5.2"/>
<circle class="f1" cx="221.3" cy="210.9" r="2.9"/>
<rect class="f2" x="90.4" y="168.8" width="5.2" height="5.2"/>
<circle class="f1" cx="191.8" cy="196.0" r="2.9"/>
<rect class="f2" x="191.0" y="125.0" width="5.2" height="5.2"/>
<circle class="f1" cx="161.6" cy="116.3" r="2.9"/>
<rect class="f2" x="177.1" y="92.5" width="5.2" height="5.2"/>
<circle class="f1" cx="265.5" cy="180.2" r="2.9"/>
<rect class="f2" x="109.2" y="172.6" width="5.2" height="5.2"/>
<circle class="f1" cx="283.6" cy="159.0" r="2.9"/>
<rect class="f2" x="174.1" y="120.3" width="5.2" height="5.2"/>
<circle class="f1" cx="273.1" cy="162.4" r="2.9"/>
<rect class="f2" x="215.7" y="133.8" width="5.2" height="5.2"/>
<circle class="f1" cx="270.8" cy="184.2" r="2.9"/>
<rect class="f2" x="209.4" y="143.3" width="5.2" height="5.2"/>
<circle class="f1" cx="202.8" cy="199.8" r="2.9"/>
<rect class="f2" x="216.5" y="148.9" width="5.2" height="5.2"/>
<circle class="f1" cx="289.2" cy="161.9" r="2.9"/>
<rect class="f2" x="99.2" y="143.7" width="5.2" height="5.2"/>
<circle class="f1" cx="175.1" cy="168.4" r="2.9"/>
<rect class="f2" x="155.3" y="136.9" width="5.2" height="5.2"/>
<circle class="f1" cx="149.4" cy="180.5" r="2.9"/>
<rect class="f2" x="166.9" y="88.1" width="5.2" height="5.2"/>
<circle class="f1" cx="245.7" cy="198.2" r="2.9"/>
<rect class="f2" x="220.4" y="165.4" width="5.2" height="5.2"/>
<circle class="f1" cx="294.2" cy="172.8" r="2.9"/>
<rect class="f2" x="207.5" y="117.5" width="5.2" height="5.2"/>
<circle class="f1" cx="219.3" cy="189.9" r="2.9"/>
<rect class="f2" x="216.5" y="161.7" width="5.2" height="5.2"/>
<circle class="f1" cx="153.1" cy="144.6" r="2.9"/>
<rect class="f2" x="233.1" y="136.6" width="5.2" height="5.2"/>
<circle class="f1" cx="211.2" cy="184.0" r="2.9"/>
<rect class="f2" x="109.4" y="144.0" width="5.2" height="5.2"/>
<circle class="f1" cx="272.4" cy="155.9" r="2.9"/>
<rect class="f2" x="184.8" y="114.3" width="5.2" height="5.2"/>
<circle class="f1" cx="216.8" cy="209.9" r="2.9"/>
<rect class="f2" x="133.8" y="127.4" width="5.2" height="5.2"/>
<circle class="f1" cx="302.8" cy="170.9" r="2.9"/>
<rect class="f2" x="172.4" y="91.1" width="5.2" height="5.2"/>
<circle class="f1" cx="288.2" cy="170.6" r="2.9"/>
<rect class="f2" x="187.3" y="113.1" width="5.2" height="5.2"/>
<circle class="f1" cx="241.7" cy="190.1" r="2.9"/>
<rect class="f2" x="130.2" y="110.5" width="5.2" height="5.2"/>
<circle class="f1" cx="229.2" cy="207.7" r="2.9"/>
<rect class="f2" x="123.5" y="102.5" width="5.2" height="5.2"/>
<circle class="f1" cx="280.6" cy="194.5" r="2.9"/>
<rect class="f2" x="217.7" y="151.3" width="5.2" height="5.2"/>
<circle class="f1" cx="173.3" cy="138.3" r="2.9"/>
<rect class="f2" x="200.5" y="144.5" width="5.2" height="5.2"/>
<circle class="f1" cx="170.9" cy="175.6" r="2.9"/>
<rect class="f2" x="190.3" y="114.9" width="5.2" height="5.2"/>
<circle class="f1" cx="168.2" cy="143.5" r="2.9"/>
<rect class="f2" x="194.9" y="128.9" width="5.2" height="5.2"/>
<circle class="f1" cx="262.4" cy="218.4" r="2.9"/>
<rect class="f2" x="106.4" y="137.4" width="5.2" height="5.2"/>
<circle class="f1" cx="189.1" cy="184.8" r="2.9"/>
<rect class="f2" x="182.5" y="95.6" width="5.2" height="5.2"/>
<circle class="f1" cx="216.7" cy="196.9" r="2.9"/>
<rect class="f2" x="152.7" y="104.9" width="5.2" height="5.2"/>
<circle class="f1" cx="291.4" cy="193.3" r="2.9"/>
<rect class="f2" x="91.6" y="146.0" width="5.2" height="5.2"/>
<circle class="f1" cx="213.8" cy="197.9" r="2.9"/>
<rect class="f2" x="133.1" y="131.5" width="5.2" height="5.2"/>
<circle class="f1" cx="199.1" cy="208.6" r="2.9"/>
<rect class="f2" x="112.2" y="141.3" width="5.2" height="5.2"/>
<circle class="f1" cx="171.4" cy="180.1" r="2.9"/>
<rect class="f2" x="126.4" y="156.0" width="5.2" height="5.2"/>
<circle class="f1" cx="219.7" cy="188.5" r="2.9"/>
<rect class="f2" x="115.2" y="98.4" width="5.2" height="5.2"/>
<circle class="f1" cx="235.9" cy="200.4" r="2.9"/>
<rect class="f2" x="199.7" y="93.9" width="5.2" height="5.2"/>
<circle class="f1" cx="233.3" cy="195.4" r="2.9"/>
<rect class="f2" x="226.0" y="177.7" width="5.2" height="5.2"/>
<circle class="f1" cx="153.3" cy="129.2" r="2.9"/>
<rect class="f2" x="165.5" y="99.5" width="5.2" height="5.2"/>
<circle class="f1" cx="229.7" cy="208.5" r="2.9"/>
<rect class="f2" x="111.3" y="148.0" width="5.2" height="5.2"/>
<text x="390" y="20" class="th">Decision tree, depth 4</text>
<text x="640" y="20" text-anchor="end">87%</text>
<mask id="lrm1"><rect x="390" y="30" width="250" height="250" fill="white"/><path d="M390 280.0H459.5L459.5 183.1H390ZM390 183.1H459.5L459.6 180.0H390ZM390 180.0H459.6L459.6 170.6H390ZM390 170.6H459.6L460.3 167.5H390ZM390 167.5H460.3L460.3 155.0H390ZM390 155.0H460.3L460.3 153.4H390ZM390 153.4H464.4L464.4 151.9H390ZM487.6 153.4H640L640 151.9H487.6ZM390 151.9H464.4L464.4 139.4H390ZM487.6 151.9H640L640 139.4H487.6ZM390 139.4H464.4L464.4 136.2H390ZM487.6 139.4H640L640 136.2H487.4ZM390 136.2H464.4L464.4 114.4H390ZM487.4 136.2H640L640 114.4H487.4ZM390 114.4H464.4L464.4 112.8H390ZM487.4 114.4H640L640 112.8H487.4ZM390 112.8H640L640 111.2H390ZM390 111.2H640L640 30.0H390Z" fill="black"/></mask>
<rect class="f1" x="390" y="30" width="250" height="250" fill-opacity="0.18" mask="url(#lrm1)"/>
<path class="f2" fill-opacity="0.2" d="M390 280.0H459.5L459.5 183.1H390ZM390 183.1H459.5L459.6 180.0H390ZM390 180.0H459.6L459.6 170.6H390ZM390 170.6H459.6L460.3 167.5H390ZM390 167.5H460.3L460.3 155.0H390ZM390 155.0H460.3L460.3 153.4H390ZM390 153.4H464.4L464.4 151.9H390ZM487.6 153.4H640L640 151.9H487.6ZM390 151.9H464.4L464.4 139.4H390ZM487.6 151.9H640L640 139.4H487.6ZM390 139.4H464.4L464.4 136.2H390ZM487.6 139.4H640L640 136.2H487.4ZM390 136.2H464.4L464.4 114.4H390ZM487.4 136.2H640L640 114.4H487.4ZM390 114.4H464.4L464.4 112.8H390ZM487.4 114.4H640L640 112.8H487.4ZM390 112.8H640L640 111.2H390ZM390 111.2H640L640 30.0H390Z"/>
<circle class="f1" cx="600.1" cy="161.9" r="2.9"/>
<rect class="f2" x="437.5" y="144.2" width="5.2" height="5.2"/>
<circle class="f1" cx="534.9" cy="200.3" r="2.9"/>
<rect class="f2" x="511.3" y="127.0" width="5.2" height="5.2"/>
<circle class="f1" cx="463.6" cy="125.5" r="2.9"/>
<rect class="f2" x="515.0" y="121.8" width="5.2" height="5.2"/>
<circle class="f1" cx="539.9" cy="182.5" r="2.9"/>
<rect class="f2" x="513.1" y="166.0" width="5.2" height="5.2"/>
<circle class="f1" cx="479.6" cy="140.8" r="2.9"/>
<rect class="f2" x="417.1" y="170.7" width="5.2" height="5.2"/>
<circle class="f1" cx="574.3" cy="171.7" r="2.9"/>
<rect class="f2" x="554.4" y="132.6" width="5.2" height="5.2"/>
<circle class="f1" cx="522.0" cy="166.9" r="2.9"/>
<rect class="f2" x="406.6" y="170.1" width="5.2" height="5.2"/>
<circle class="f1" cx="606.0" cy="153.1" r="2.9"/>
<rect class="f2" x="438.8" y="133.8" width="5.2" height="5.2"/>
<circle class="f1" cx="514.6" cy="192.0" r="2.9"/>
<rect class="f2" x="485.6" y="82.1" width="5.2" height="5.2"/>
<circle class="f1" cx="579.0" cy="209.2" r="2.9"/>
<rect class="f2" x="529.5" y="138.0" width="5.2" height="5.2"/>
<circle class="f1" cx="550.4" cy="227.2" r="2.9"/>
<rect class="f2" x="515.0" y="121.0" width="5.2" height="5.2"/>
<circle class="f1" cx="619.2" cy="175.1" r="2.9"/>
<rect class="f2" x="550.7" y="145.6" width="5.2" height="5.2"/>
<circle class="f1" cx="570.9" cy="194.6" r="2.9"/>
<rect class="f2" x="445.9" y="121.7" width="5.2" height="5.2"/>
<circle class="f1" cx="509.7" cy="176.2" r="2.9"/>
<rect class="f2" x="436.2" y="149.6" width="5.2" height="5.2"/>
<circle class="f1" cx="602.6" cy="174.6" r="2.9"/>
<rect class="f2" x="543.6" y="165.4" width="5.2" height="5.2"/>
<circle class="f1" cx="618.8" cy="191.5" r="2.9"/>
<rect class="f2" x="559.5" y="151.3" width="5.2" height="5.2"/>
<circle class="f1" cx="544.6" cy="187.3" r="2.9"/>
<rect class="f2" x="466.3" y="105.6" width="5.2" height="5.2"/>
<circle class="f1" cx="506.8" cy="206.6" r="2.9"/>
<rect class="f2" x="499.3" y="101.5" width="5.2" height="5.2"/>
<circle class="f1" cx="594.3" cy="188.8" r="2.9"/>
<rect class="f2" x="510.6" y="122.4" width="5.2" height="5.2"/>
<circle class="f1" cx="499.5" cy="161.9" r="2.9"/>
<rect class="f2" x="441.1" y="125.6" width="5.2" height="5.2"/>
<circle class="f1" cx="535.5" cy="184.5" r="2.9"/>
<rect class="f2" x="435.1" y="123.1" width="5.2" height="5.2"/>
<circle class="f1" cx="498.2" cy="197.7" r="2.9"/>
<rect class="f2" x="505.8" y="107.1" width="5.2" height="5.2"/>
<circle class="f1" cx="598.1" cy="187.4" r="2.9"/>
<rect class="f2" x="459.5" y="104.2" width="5.2" height="5.2"/>
<circle class="f1" cx="543.3" cy="206.2" r="2.9"/>
<rect class="f2" x="523.1" y="122.2" width="5.2" height="5.2"/>
<circle class="f1" cx="487.5" cy="130.2" r="2.9"/>
<rect class="f2" x="431.6" y="138.4" width="5.2" height="5.2"/>
<circle class="f1" cx="496.1" cy="160.2" r="2.9"/>
<rect class="f2" x="425.2" y="132.6" width="5.2" height="5.2"/>
<circle class="f1" cx="517.2" cy="189.7" r="2.9"/>
<rect class="f2" x="433.8" y="168.5" width="5.2" height="5.2"/>
<circle class="f1" cx="504.7" cy="183.9" r="2.9"/>
<rect class="f2" x="420.1" y="146.8" width="5.2" height="5.2"/>
<circle class="f1" cx="540.6" cy="179.2" r="2.9"/>
<rect class="f2" x="535.9" y="126.8" width="5.2" height="5.2"/>
<circle class="f1" cx="584.8" cy="183.3" r="2.9"/>
<rect class="f2" x="446.5" y="118.2" width="5.2" height="5.2"/>
<circle class="f1" cx="566.4" cy="175.9" r="2.9"/>
<rect class="f2" x="487.7" y="105.0" width="5.2" height="5.2"/>
<circle class="f1" cx="499.5" cy="209.0" r="2.9"/>
<rect class="f2" x="461.0" y="115.7" width="5.2" height="5.2"/>
<circle class="f1" cx="483.6" cy="159.1" r="2.9"/>
<rect class="f2" x="433.5" y="106.0" width="5.2" height="5.2"/>
<circle class="f1" cx="563.3" cy="207.6" r="2.9"/>
<rect class="f2" x="494.0" y="108.2" width="5.2" height="5.2"/>
<circle class="f1" cx="606.0" cy="183.8" r="2.9"/>
<rect class="f2" x="513.5" y="119.0" width="5.2" height="5.2"/>
<circle class="f1" cx="511.9" cy="183.3" r="2.9"/>
<rect class="f2" x="430.1" y="139.7" width="5.2" height="5.2"/>
<circle class="f1" cx="515.3" cy="191.7" r="2.9"/>
<rect class="f2" x="453.5" y="121.5" width="5.2" height="5.2"/>
<circle class="f1" cx="579.7" cy="171.9" r="2.9"/>
<rect class="f2" x="417.1" y="170.9" width="5.2" height="5.2"/>
<circle class="f1" cx="595.5" cy="158.4" r="2.9"/>
<rect class="f2" x="432.8" y="129.4" width="5.2" height="5.2"/>
<circle class="f1" cx="581.3" cy="168.1" r="2.9"/>
<rect class="f2" x="503.9" y="155.7" width="5.2" height="5.2"/>
<circle class="f1" cx="610.2" cy="175.4" r="2.9"/>
<rect class="f2" x="432.2" y="133.5" width="5.2" height="5.2"/>
<circle class="f1" cx="549.3" cy="192.2" r="2.9"/>
<rect class="f2" x="471.7" y="121.8" width="5.2" height="5.2"/>
<circle class="f1" cx="541.3" cy="210.9" r="2.9"/>
<rect class="f2" x="410.4" y="168.8" width="5.2" height="5.2"/>
<circle class="f1" cx="511.8" cy="196.0" r="2.9"/>
<rect class="f2" x="511.0" y="125.0" width="5.2" height="5.2"/>
<circle class="f1" cx="481.6" cy="116.3" r="2.9"/>
<rect class="f2" x="497.1" y="92.5" width="5.2" height="5.2"/>
<circle class="f1" cx="585.5" cy="180.2" r="2.9"/>
<rect class="f2" x="429.2" y="172.6" width="5.2" height="5.2"/>
<circle class="f1" cx="603.6" cy="159.0" r="2.9"/>
<rect class="f2" x="494.1" y="120.3" width="5.2" height="5.2"/>
<circle class="f1" cx="593.1" cy="162.4" r="2.9"/>
<rect class="f2" x="535.7" y="133.8" width="5.2" height="5.2"/>
<circle class="f1" cx="590.8" cy="184.2" r="2.9"/>
<rect class="f2" x="529.4" y="143.3" width="5.2" height="5.2"/>
<circle class="f1" cx="522.8" cy="199.8" r="2.9"/>
<rect class="f2" x="536.5" y="148.9" width="5.2" height="5.2"/>
<circle class="f1" cx="609.2" cy="161.9" r="2.9"/>
<rect class="f2" x="419.2" y="143.7" width="5.2" height="5.2"/>
<circle class="f1" cx="495.1" cy="168.4" r="2.9"/>
<rect class="f2" x="475.3" y="136.9" width="5.2" height="5.2"/>
<circle class="f1" cx="469.4" cy="180.5" r="2.9"/>
<rect class="f2" x="486.9" y="88.1" width="5.2" height="5.2"/>
<circle class="f1" cx="565.7" cy="198.2" r="2.9"/>
<rect class="f2" x="540.4" y="165.4" width="5.2" height="5.2"/>
<circle class="f1" cx="614.2" cy="172.8" r="2.9"/>
<rect class="f2" x="527.5" y="117.5" width="5.2" height="5.2"/>
<circle class="f1" cx="539.3" cy="189.9" r="2.9"/>
<rect class="f2" x="536.5" y="161.7" width="5.2" height="5.2"/>
<circle class="f1" cx="473.1" cy="144.6" r="2.9"/>
<rect class="f2" x="553.1" y="136.6" width="5.2" height="5.2"/>
<circle class="f1" cx="531.2" cy="184.0" r="2.9"/>
<rect class="f2" x="429.4" y="144.0" width="5.2" height="5.2"/>
<circle class="f1" cx="592.4" cy="155.9" r="2.9"/>
<rect class="f2" x="504.8" y="114.3" width="5.2" height="5.2"/>
<circle class="f1" cx="536.8" cy="209.9" r="2.9"/>
<rect class="f2" x="453.8" y="127.4" width="5.2" height="5.2"/>
<circle class="f1" cx="622.8" cy="170.9" r="2.9"/>
<rect class="f2" x="492.4" y="91.1" width="5.2" height="5.2"/>
<circle class="f1" cx="608.2" cy="170.6" r="2.9"/>
<rect class="f2" x="507.3" y="113.1" width="5.2" height="5.2"/>
<circle class="f1" cx="561.7" cy="190.1" r="2.9"/>
<rect class="f2" x="450.2" y="110.5" width="5.2" height="5.2"/>
<circle class="f1" cx="549.2" cy="207.7" r="2.9"/>
<rect class="f2" x="443.5" y="102.5" width="5.2" height="5.2"/>
<circle class="f1" cx="600.6" cy="194.5" r="2.9"/>
<rect class="f2" x="537.7" y="151.3" width="5.2" height="5.2"/>
<circle class="f1" cx="493.3" cy="138.3" r="2.9"/>
<rect class="f2" x="520.5" y="144.5" width="5.2" height="5.2"/>
<circle class="f1" cx="490.9" cy="175.6" r="2.9"/>
<rect class="f2" x="510.3" y="114.9" width="5.2" height="5.2"/>
<circle class="f1" cx="488.2" cy="143.5" r="2.9"/>
<rect class="f2" x="514.9" y="128.9" width="5.2" height="5.2"/>
<circle class="f1" cx="582.4" cy="218.4" r="2.9"/>
<rect class="f2" x="426.4" y="137.4" width="5.2" height="5.2"/>
<circle class="f1" cx="509.1" cy="184.8" r="2.9"/>
<rect class="f2" x="502.5" y="95.6" width="5.2" height="5.2"/>
<circle class="f1" cx="536.7" cy="196.9" r="2.9"/>
<rect class="f2" x="472.7" y="104.9" width="5.2" height="5.2"/>
<circle class="f1" cx="611.4" cy="193.3" r="2.9"/>
<rect class="f2" x="411.6" y="146.0" width="5.2" height="5.2"/>
<circle class="f1" cx="533.8" cy="197.9" r="2.9"/>
<rect class="f2" x="453.1" y="131.5" width="5.2" height="5.2"/>
<circle class="f1" cx="519.1" cy="208.6" r="2.9"/>
<rect class="f2" x="432.2" y="141.3" width="5.2" height="5.2"/>
<circle class="f1" cx="491.4" cy="180.1" r="2.9"/>
<rect class="f2" x="446.4" y="156.0" width="5.2" height="5.2"/>
<circle class="f1" cx="539.7" cy="188.5" r="2.9"/>
<rect class="f2" x="435.2" y="98.4" width="5.2" height="5.2"/>
<circle class="f1" cx="555.9" cy="200.4" r="2.9"/>
<rect class="f2" x="519.7" y="93.9" width="5.2" height="5.2"/>
<circle class="f1" cx="553.3" cy="195.4" r="2.9"/>
<rect class="f2" x="546.0" y="177.7" width="5.2" height="5.2"/>
<circle class="f1" cx="473.3" cy="129.2" r="2.9"/>
<rect class="f2" x="485.5" y="99.5" width="5.2" height="5.2"/>
<circle class="f1" cx="549.7" cy="208.5" r="2.9"/>
<rect class="f2" x="431.3" y="148.0" width="5.2" height="5.2"/>
<text x="70" y="320" class="th">RBF kernel</text>
<text x="320" y="320" text-anchor="end">97%</text>
<mask id="lrm2"><rect x="70" y="330" width="250" height="250" fill="white"/><path d="M70 580.0H111.3L112.3 576.9H70ZM70 576.9H112.3L113.3 573.8H70ZM70 573.8H113.3L114.2 570.6H70ZM70 570.6H114.2L115.2 567.5H70ZM70 567.5H115.2L116.1 564.4H70ZM70 564.4H116.1L117 561.2H70ZM70 561.2H117L117.9 558.1H70ZM70 558.1H117.9L118.8 555.0H70ZM70 555.0H118.8L119.7 551.9H70ZM70 551.9H119.7L120.5 548.8H70ZM70 548.8H120.5L121.4 545.6H70ZM70 545.6H121.4L122.2 542.5H70ZM70 542.5H122.2L123.1 539.4H70ZM70 539.4H123.1L123.9 536.2H70ZM70 536.2H123.9L124.7 533.1H70ZM70 533.1H124.7L125.5 530.0H70ZM70 530.0H125.5L126.2 526.9H70ZM70 526.9H126.2L127 523.8H70ZM70 523.8H127L127.8 520.6H70ZM70 520.6H127.8L128.5 517.5H70ZM70 517.5H128.5L129.2 514.4H70ZM70 514.4H129.2L129.9 511.2H70ZM70 511.2H129.9L130.6 508.1H70ZM70 508.1H130.6L131.3 505.0H70ZM70 505.0H131.3L131.9 501.9H70ZM70 501.9H131.9L132.5 498.8H70ZM70 498.8H132.5L133.1 495.6H70ZM70 495.6H133.1L133.7 492.5H70ZM70 492.5H133.7L134.2 489.4H70ZM70 489.4H134.2L134.7 486.2H70ZM70 486.2H134.7L135.2 483.1H70ZM70 483.1H135.2L135.7 480.0H70ZM70 480.0H135.7L136.1 476.9H70ZM70 476.9H136.1L136.6 473.8H70ZM70 473.8H136.6L136.6 472.2H70ZM70 472.2H137L137 470.6H70ZM208.5 472.2H234.5L234.5 470.6H208.5ZM70 470.6H137L137.4 467.5H70ZM208.5 470.6H234.5L240 467.5H202.6ZM70 467.5H137.4L137.9 464.4H70ZM202.6 467.5H240L243.8 464.4H198.6ZM70 464.4H137.9L138.4 461.2H70ZM198.6 464.4H243.8L246.8 461.2H195.4ZM70 461.2H138.4L138.9 458.1H70ZM195.4 461.2H246.8L249.2 458.1H192.8ZM70 458.1H138.9L139.5 455.0H70ZM192.8 458.1H249.2L251.3 455.0H190.6ZM70 455.0H139.5L140.3 451.9H70ZM190.6 455.0H251.3L253.2 451.9H188.5ZM70 451.9H140.3L141.1 448.8H70ZM188.5 451.9H253.2L254.8 448.8H186.6ZM70 448.8H141.1L142.1 445.6H70ZM186.6 448.8H254.8L256.3 445.6H184.7ZM70 445.6H142.1L143.3 442.5H70ZM184.7 445.6H256.3L257.6 442.5H182.8ZM70 442.5H143.3L144.9 439.4H70ZM182.8 442.5H257.6L258.9 439.4H180.7ZM70 439.4H144.9L146.8 436.2H70ZM180.7 439.4H258.9L260 436.2H178.3ZM70 436.2H146.8L149.4 433.1H70ZM178.3 436.2H260L261.1 433.1H175.3ZM70 433.1H149.4L153.1 430.0H70ZM175.3 433.1H261.1L262.2 430.0H171.1ZM70 430.0H153.1L153.1 428.4H70ZM171.1 430.0H262.2L262.2 428.4H171.1ZM70 428.4H263.1L263.1 426.9H70ZM70 426.9H263.1L264.1 423.8H70ZM70 423.8H264.1L265 420.6H70ZM70 420.6H265L265.9 417.5H70ZM70 417.5H265.9L266.8 414.4H70ZM70 414.4H266.8L267.6 411.2H70ZM70 411.2H267.6L268.5 408.1H70ZM70 408.1H268.5L269.3 405.0H70ZM70 405.0H269.3L270.2 401.9H70ZM70 401.9H270.2L271 398.8H70ZM70 398.8H271L271.9 395.6H70ZM70 395.6H271.9L272.8 392.5H70ZM70 392.5H272.8L273.7 389.4H70ZM70 389.4H273.7L274.6 386.2H70ZM70 386.2H274.6L275.6 383.1H70ZM70 383.1H275.6L276.5 380.0H70ZM70 380.0H276.5L277.6 376.9H70ZM70 376.9H277.6L278.6 373.8H70ZM70 373.8H278.6L279.7 370.6H70ZM70 370.6H279.7L280.8 367.5H70ZM70 367.5H280.8L282 364.4H70ZM70 364.4H282L283.1 361.2H70ZM70 361.2H283.1L284.4 358.1H70ZM70 358.1H284.4L285.6 355.0H70ZM70 355.0H285.6L287 351.9H70ZM70 351.9H287L288.3 348.8H70ZM70 348.8H288.3L289.7 345.6H70ZM70 345.6H289.7L291.2 342.5H70ZM70 342.5H291.2L292.7 339.4H70ZM70 339.4H292.7L294.2 336.2H70ZM70 336.2H294.2L295.8 333.1H70ZM70 333.1H295.8L297.4 330.0H70Z" fill="black"/></mask>
<rect class="f1" x="70" y="330" width="250" height="250" fill-opacity="0.18" mask="url(#lrm2)"/>
<path class="f2" fill-opacity="0.2" d="M70 580.0H111.3L112.3 576.9H70ZM70 576.9H112.3L113.3 573.8H70ZM70 573.8H113.3L114.2 570.6H70ZM70 570.6H114.2L115.2 567.5H70ZM70 567.5H115.2L116.1 564.4H70ZM70 564.4H116.1L117 561.2H70ZM70 561.2H117L117.9 558.1H70ZM70 558.1H117.9L118.8 555.0H70ZM70 555.0H118.8L119.7 551.9H70ZM70 551.9H119.7L120.5 548.8H70ZM70 548.8H120.5L121.4 545.6H70ZM70 545.6H121.4L122.2 542.5H70ZM70 542.5H122.2L123.1 539.4H70ZM70 539.4H123.1L123.9 536.2H70ZM70 536.2H123.9L124.7 533.1H70ZM70 533.1H124.7L125.5 530.0H70ZM70 530.0H125.5L126.2 526.9H70ZM70 526.9H126.2L127 523.8H70ZM70 523.8H127L127.8 520.6H70ZM70 520.6H127.8L128.5 517.5H70ZM70 517.5H128.5L129.2 514.4H70ZM70 514.4H129.2L129.9 511.2H70ZM70 511.2H129.9L130.6 508.1H70ZM70 508.1H130.6L131.3 505.0H70ZM70 505.0H131.3L131.9 501.9H70ZM70 501.9H131.9L132.5 498.8H70ZM70 498.8H132.5L133.1 495.6H70ZM70 495.6H133.1L133.7 492.5H70ZM70 492.5H133.7L134.2 489.4H70ZM70 489.4H134.2L134.7 486.2H70ZM70 486.2H134.7L135.2 483.1H70ZM70 483.1H135.2L135.7 480.0H70ZM70 480.0H135.7L136.1 476.9H70ZM70 476.9H136.1L136.6 473.8H70ZM70 473.8H136.6L136.6 472.2H70ZM70 472.2H137L137 470.6H70ZM208.5 472.2H234.5L234.5 470.6H208.5ZM70 470.6H137L137.4 467.5H70ZM208.5 470.6H234.5L240 467.5H202.6ZM70 467.5H137.4L137.9 464.4H70ZM202.6 467.5H240L243.8 464.4H198.6ZM70 464.4H137.9L138.4 461.2H70ZM198.6 464.4H243.8L246.8 461.2H195.4ZM70 461.2H138.4L138.9 458.1H70ZM195.4 461.2H246.8L249.2 458.1H192.8ZM70 458.1H138.9L139.5 455.0H70ZM192.8 458.1H249.2L251.3 455.0H190.6ZM70 455.0H139.5L140.3 451.9H70ZM190.6 455.0H251.3L253.2 451.9H188.5ZM70 451.9H140.3L141.1 448.8H70ZM188.5 451.9H253.2L254.8 448.8H186.6ZM70 448.8H141.1L142.1 445.6H70ZM186.6 448.8H254.8L256.3 445.6H184.7ZM70 445.6H142.1L143.3 442.5H70ZM184.7 445.6H256.3L257.6 442.5H182.8ZM70 442.5H143.3L144.9 439.4H70ZM182.8 442.5H257.6L258.9 439.4H180.7ZM70 439.4H144.9L146.8 436.2H70ZM180.7 439.4H258.9L260 436.2H178.3ZM70 436.2H146.8L149.4 433.1H70ZM178.3 436.2H260L261.1 433.1H175.3ZM70 433.1H149.4L153.1 430.0H70ZM175.3 433.1H261.1L262.2 430.0H171.1ZM70 430.0H153.1L153.1 428.4H70ZM171.1 430.0H262.2L262.2 428.4H171.1ZM70 428.4H263.1L263.1 426.9H70ZM70 426.9H263.1L264.1 423.8H70ZM70 423.8H264.1L265 420.6H70ZM70 420.6H265L265.9 417.5H70ZM70 417.5H265.9L266.8 414.4H70ZM70 414.4H266.8L267.6 411.2H70ZM70 411.2H267.6L268.5 408.1H70ZM70 408.1H268.5L269.3 405.0H70ZM70 405.0H269.3L270.2 401.9H70ZM70 401.9H270.2L271 398.8H70ZM70 398.8H271L271.9 395.6H70ZM70 395.6H271.9L272.8 392.5H70ZM70 392.5H272.8L273.7 389.4H70ZM70 389.4H273.7L274.6 386.2H70ZM70 386.2H274.6L275.6 383.1H70ZM70 383.1H275.6L276.5 380.0H70ZM70 380.0H276.5L277.6 376.9H70ZM70 376.9H277.6L278.6 373.8H70ZM70 373.8H278.6L279.7 370.6H70ZM70 370.6H279.7L280.8 367.5H70ZM70 367.5H280.8L282 364.4H70ZM70 364.4H282L283.1 361.2H70ZM70 361.2H283.1L284.4 358.1H70ZM70 358.1H284.4L285.6 355.0H70ZM70 355.0H285.6L287 351.9H70ZM70 351.9H287L288.3 348.8H70ZM70 348.8H288.3L289.7 345.6H70ZM70 345.6H289.7L291.2 342.5H70ZM70 342.5H291.2L292.7 339.4H70ZM70 339.4H292.7L294.2 336.2H70ZM70 336.2H294.2L295.8 333.1H70ZM70 333.1H295.8L297.4 330.0H70Z"/>
<circle class="f1" cx="280.1" cy="461.9" r="2.9"/>
<rect class="f2" x="117.5" y="444.2" width="5.2" height="5.2"/>
<circle class="f1" cx="214.9" cy="500.3" r="2.9"/>
<rect class="f2" x="191.3" y="427.0" width="5.2" height="5.2"/>
<circle class="f1" cx="143.6" cy="425.5" r="2.9"/>
<rect class="f2" x="195.0" y="421.8" width="5.2" height="5.2"/>
<circle class="f1" cx="219.9" cy="482.5" r="2.9"/>
<rect class="f2" x="193.1" y="466.0" width="5.2" height="5.2"/>
<circle class="f1" cx="159.6" cy="440.8" r="2.9"/>
<rect class="f2" x="97.1" y="470.7" width="5.2" height="5.2"/>
<circle class="f1" cx="254.3" cy="471.7" r="2.9"/>
<rect class="f2" x="234.4" y="432.6" width="5.2" height="5.2"/>
<circle class="f1" cx="202.0" cy="466.9" r="2.9"/>
<rect class="f2" x="86.6" y="470.1" width="5.2" height="5.2"/>
<circle class="f1" cx="286.0" cy="453.1" r="2.9"/>
<rect class="f2" x="118.8" y="433.8" width="5.2" height="5.2"/>
<circle class="f1" cx="194.6" cy="492.0" r="2.9"/>
<rect class="f2" x="165.6" y="382.1" width="5.2" height="5.2"/>
<circle class="f1" cx="259.0" cy="509.2" r="2.9"/>
<rect class="f2" x="209.5" y="438.0" width="5.2" height="5.2"/>
<circle class="f1" cx="230.4" cy="527.2" r="2.9"/>
<rect class="f2" x="195.0" y="421.0" width="5.2" height="5.2"/>
<circle class="f1" cx="299.2" cy="475.1" r="2.9"/>
<rect class="f2" x="230.7" y="445.6" width="5.2" height="5.2"/>
<circle class="f1" cx="250.9" cy="494.6" r="2.9"/>
<rect class="f2" x="125.9" y="421.7" width="5.2" height="5.2"/>
<circle class="f1" cx="189.7" cy="476.2" r="2.9"/>
<rect class="f2" x="116.2" y="449.6" width="5.2" height="5.2"/>
<circle class="f1" cx="282.6" cy="474.6" r="2.9"/>
<rect class="f2" x="223.6" y="465.4" width="5.2" height="5.2"/>
<circle class="f1" cx="298.8" cy="491.5" r="2.9"/>
<rect class="f2" x="239.5" y="451.3" width="5.2" height="5.2"/>
<circle class="f1" cx="224.6" cy="487.3" r="2.9"/>
<rect class="f2" x="146.3" y="405.6" width="5.2" height="5.2"/>
<circle class="f1" cx="186.8" cy="506.6" r="2.9"/>
<rect class="f2" x="179.3" y="401.5" width="5.2" height="5.2"/>
<circle class="f1" cx="274.3" cy="488.8" r="2.9"/>
<rect class="f2" x="190.6" y="422.4" width="5.2" height="5.2"/>
<circle class="f1" cx="179.5" cy="461.9" r="2.9"/>
<rect class="f2" x="121.1" y="425.6" width="5.2" height="5.2"/>
<circle class="f1" cx="215.5" cy="484.5" r="2.9"/>
<rect class="f2" x="115.1" y="423.1" width="5.2" height="5.2"/>
<circle class="f1" cx="178.2" cy="497.7" r="2.9"/>
<rect class="f2" x="185.8" y="407.1" width="5.2" height="5.2"/>
<circle class="f1" cx="278.1" cy="487.4" r="2.9"/>
<rect class="f2" x="139.5" y="404.2" width="5.2" height="5.2"/>
<circle class="f1" cx="223.3" cy="506.2" r="2.9"/>
<rect class="f2" x="203.1" y="422.2" width="5.2" height="5.2"/>
<circle class="f1" cx="167.5" cy="430.2" r="2.9"/>
<rect class="f2" x="111.6" y="438.4" width="5.2" height="5.2"/>
<circle class="f1" cx="176.1" cy="460.2" r="2.9"/>
<rect class="f2" x="105.2" y="432.6" width="5.2" height="5.2"/>
<circle class="f1" cx="197.2" cy="489.7" r="2.9"/>
<rect class="f2" x="113.8" y="468.5" width="5.2" height="5.2"/>
<circle class="f1" cx="184.7" cy="483.9" r="2.9"/>
<rect class="f2" x="100.1" y="446.8" width="5.2" height="5.2"/>
<circle class="f1" cx="220.6" cy="479.2" r="2.9"/>
<rect class="f2" x="215.9" y="426.8" width="5.2" height="5.2"/>
<circle class="f1" cx="264.8" cy="483.3" r="2.9"/>
<rect class="f2" x="126.5" y="418.2" width="5.2" height="5.2"/>
<circle class="f1" cx="246.4" cy="475.9" r="2.9"/>
<rect class="f2" x="167.7" y="405.0" width="5.2" height="5.2"/>
<circle class="f1" cx="179.5" cy="509.0" r="2.9"/>
<rect class="f2" x="141.0" y="415.7" width="5.2" height="5.2"/>
<circle class="f1" cx="163.6" cy="459.1" r="2.9"/>
<rect class="f2" x="113.5" y="406.0" width="5.2" height="5.2"/>
<circle class="f1" cx="243.3" cy="507.6" r="2.9"/>
<rect class="f2" x="174.0" y="408.2" width="5.2" height="5.2"/>
<circle class="f1" cx="286.0" cy="483.8" r="2.9"/>
<rect class="f2" x="193.5" y="419.0" width="5.2" height="5.2"/>
<circle class="f1" cx="191.9" cy="483.3" r="2.9"/>
<rect class="f2" x="110.1" y="439.7" width="5.2" height="5.2"/>
<circle class="f1" cx="195.3" cy="491.7" r="2.9"/>
<rect class="f2" x="133.5" y="421.5" width="5.2" height="5.2"/>
<circle class="f1" cx="259.7" cy="471.9" r="2.9"/>
<rect class="f2" x="97.1" y="470.9" width="5.2" height="5.2"/>
<circle class="f1" cx="275.5" cy="458.4" r="2.9"/>
<rect class="f2" x="112.8" y="429.4" width="5.2" height="5.2"/>
<circle class="f1" cx="261.3" cy="468.1" r="2.9"/>
<rect class="f2" x="183.9" y="455.7" width="5.2" height="5.2"/>
<circle class="f1" cx="290.2" cy="475.4" r="2.9"/>
<rect class="f2" x="112.2" y="433.5" width="5.2" height="5.2"/>
<circle class="f1" cx="229.3" cy="492.2" r="2.9"/>
<rect class="f2" x="151.7" y="421.8" width="5.2" height="5.2"/>
<circle class="f1" cx="221.3" cy="510.9" r="2.9"/>
<rect class="f2" x="90.4" y="468.8" width="5.2" height="5.2"/>
<circle class="f1" cx="191.8" cy="496.0" r="2.9"/>
<rect class="f2" x="191.0" y="425.0" width="5.2" height="5.2"/>
<circle class="f1" cx="161.6" cy="416.3" r="2.9"/>
<rect class="f2" x="177.1" y="392.5" width="5.2" height="5.2"/>
<circle class="f1" cx="265.5" cy="480.2" r="2.9"/>
<rect class="f2" x="109.2" y="472.6" width="5.2" height="5.2"/>
<circle class="f1" cx="283.6" cy="459.0" r="2.9"/>
<rect class="f2" x="174.1" y="420.3" width="5.2" height="5.2"/>
<circle class="f1" cx="273.1" cy="462.4" r="2.9"/>
<rect class="f2" x="215.7" y="433.8" width="5.2" height="5.2"/>
<circle class="f1" cx="270.8" cy="484.2" r="2.9"/>
<rect class="f2" x="209.4" y="443.3" width="5.2" height="5.2"/>
<circle class="f1" cx="202.8" cy="499.8" r="2.9"/>
<rect class="f2" x="216.5" y="448.9" width="5.2" height="5.2"/>
<circle class="f1" cx="289.2" cy="461.9" r="2.9"/>
<rect class="f2" x="99.2" y="443.7" width="5.2" height="5.2"/>
<circle class="f1" cx="175.1" cy="468.4" r="2.9"/>
<rect class="f2" x="155.3" y="436.9" width="5.2" height="5.2"/>
<circle class="f1" cx="149.4" cy="480.5" r="2.9"/>
<rect class="f2" x="166.9" y="388.1" width="5.2" height="5.2"/>
<circle class="f1" cx="245.7" cy="498.2" r="2.9"/>
<rect class="f2" x="220.4" y="465.4" width="5.2" height="5.2"/>
<circle class="f1" cx="294.2" cy="472.8" r="2.9"/>
<rect class="f2" x="207.5" y="417.5" width="5.2" height="5.2"/>
<circle class="f1" cx="219.3" cy="489.9" r="2.9"/>
<rect class="f2" x="216.5" y="461.7" width="5.2" height="5.2"/>
<circle class="f1" cx="153.1" cy="444.6" r="2.9"/>
<rect class="f2" x="233.1" y="436.6" width="5.2" height="5.2"/>
<circle class="f1" cx="211.2" cy="484.0" r="2.9"/>
<rect class="f2" x="109.4" y="444.0" width="5.2" height="5.2"/>
<circle class="f1" cx="272.4" cy="455.9" r="2.9"/>
<rect class="f2" x="184.8" y="414.3" width="5.2" height="5.2"/>
<circle class="f1" cx="216.8" cy="509.9" r="2.9"/>
<rect class="f2" x="133.8" y="427.4" width="5.2" height="5.2"/>
<circle class="f1" cx="302.8" cy="470.9" r="2.9"/>
<rect class="f2" x="172.4" y="391.1" width="5.2" height="5.2"/>
<circle class="f1" cx="288.2" cy="470.6" r="2.9"/>
<rect class="f2" x="187.3" y="413.1" width="5.2" height="5.2"/>
<circle class="f1" cx="241.7" cy="490.1" r="2.9"/>
<rect class="f2" x="130.2" y="410.5" width="5.2" height="5.2"/>
<circle class="f1" cx="229.2" cy="507.7" r="2.9"/>
<rect class="f2" x="123.5" y="402.5" width="5.2" height="5.2"/>
<circle class="f1" cx="280.6" cy="494.5" r="2.9"/>
<rect class="f2" x="217.7" y="451.3" width="5.2" height="5.2"/>
<circle class="f1" cx="173.3" cy="438.3" r="2.9"/>
<rect class="f2" x="200.5" y="444.5" width="5.2" height="5.2"/>
<circle class="f1" cx="170.9" cy="475.6" r="2.9"/>
<rect class="f2" x="190.3" y="414.9" width="5.2" height="5.2"/>
<circle class="f1" cx="168.2" cy="443.5" r="2.9"/>
<rect class="f2" x="194.9" y="428.9" width="5.2" height="5.2"/>
<circle class="f1" cx="262.4" cy="518.4" r="2.9"/>
<rect class="f2" x="106.4" y="437.4" width="5.2" height="5.2"/>
<circle class="f1" cx="189.1" cy="484.8" r="2.9"/>
<rect class="f2" x="182.5" y="395.6" width="5.2" height="5.2"/>
<circle class="f1" cx="216.7" cy="496.9" r="2.9"/>
<rect class="f2" x="152.7" y="404.9" width="5.2" height="5.2"/>
<circle class="f1" cx="291.4" cy="493.3" r="2.9"/>
<rect class="f2" x="91.6" y="446.0" width="5.2" height="5.2"/>
<circle class="f1" cx="213.8" cy="497.9" r="2.9"/>
<rect class="f2" x="133.1" y="431.5" width="5.2" height="5.2"/>
<circle class="f1" cx="199.1" cy="508.6" r="2.9"/>
<rect class="f2" x="112.2" y="441.3" width="5.2" height="5.2"/>
<circle class="f1" cx="171.4" cy="480.1" r="2.9"/>
<rect class="f2" x="126.4" y="456.0" width="5.2" height="5.2"/>
<circle class="f1" cx="219.7" cy="488.5" r="2.9"/>
<rect class="f2" x="115.2" y="398.4" width="5.2" height="5.2"/>
<circle class="f1" cx="235.9" cy="500.4" r="2.9"/>
<rect class="f2" x="199.7" y="393.9" width="5.2" height="5.2"/>
<circle class="f1" cx="233.3" cy="495.4" r="2.9"/>
<rect class="f2" x="226.0" y="477.7" width="5.2" height="5.2"/>
<circle class="f1" cx="153.3" cy="429.2" r="2.9"/>
<rect class="f2" x="165.5" y="399.5" width="5.2" height="5.2"/>
<circle class="f1" cx="229.7" cy="508.5" r="2.9"/>
<rect class="f2" x="111.3" y="448.0" width="5.2" height="5.2"/>
<text x="390" y="320" class="th">MLP, two hidden layers of 16</text>
<text x="640" y="320" text-anchor="end">95%</text>
<mask id="lrm3"><rect x="390" y="330" width="250" height="250" fill="white"/><path d="M390 580.0H407.8L409.3 576.9H390ZM390 576.9H409.3L410.7 573.8H390ZM390 573.8H410.7L412.2 570.6H390ZM390 570.6H412.2L413.7 567.5H390ZM390 567.5H413.7L415.2 564.4H390ZM390 564.4H415.2L416.7 561.2H390ZM390 561.2H416.7L418.1 558.1H390ZM390 558.1H418.1L419.6 555.0H390ZM390 555.0H419.6L421.1 551.9H390ZM390 551.9H421.1L422.6 548.8H390ZM390 548.8H422.6L424.1 545.6H390ZM390 545.6H424.1L425.5 542.5H390ZM390 542.5H425.5L427 539.4H390ZM390 539.4H427L428.5 536.2H390ZM390 536.2H428.5L430 533.1H390ZM390 533.1H430L431.5 530.0H390ZM390 530.0H431.5L432.9 526.9H390ZM390 526.9H432.9L434.4 523.8H390ZM390 523.8H434.4L435.9 520.6H390ZM390 520.6H435.9L437.4 517.5H390ZM390 517.5H437.4L438.9 514.4H390ZM390 514.4H438.9L440.3 511.2H390ZM390 511.2H440.3L441.8 508.1H390ZM390 508.1H441.8L443.3 505.0H390ZM390 505.0H443.3L444.8 501.9H390ZM390 501.9H444.8L446.2 498.8H390ZM390 498.8H446.2L447.7 495.6H390ZM390 495.6H447.7L449.2 492.5H390ZM390 492.5H449.2L450.7 489.4H390ZM390 489.4H450.7L452.2 486.2H390ZM390 486.2H452.2L453.6 483.1H390ZM390 483.1H453.6L453.6 481.6H390ZM390 481.6H455.1L455.1 480.0H390ZM547.3 481.6H550.6L550.6 480.0H547.3ZM390 480.0H455.1L456.6 476.9H390ZM547.3 480.0H550.6L553.8 476.9H541.1ZM390 476.9H456.6L458.1 473.8H390ZM541.1 476.9H553.8L556.9 473.8H534.9ZM390 473.8H458.1L459.5 470.6H390ZM534.9 473.8H556.9L560 470.6H528.7ZM390 470.6H459.5L460.8 467.5H390ZM528.7 470.6H560L563.1 467.5H521.7ZM390 467.5H460.8L462.1 464.4H390ZM521.7 467.5H563.1L566.2 464.4H509.2ZM390 464.4H462.1L463.4 461.2H390ZM509.2 464.4H566.2L569.3 461.2H504.7ZM390 461.2H463.4L464.7 458.1H390ZM504.7 461.2H569.3L572.4 458.1H503.5ZM390 458.1H464.7L465.9 455.0H390ZM503.5 458.1H572.4L575.4 455.0H502.7ZM390 455.0H465.9L466.6 451.9H390ZM502.7 455.0H575.4L578.5 451.9H502ZM390 451.9H466.6L467.4 448.8H390ZM502 451.9H578.5L581.9 448.8H501.2ZM390 448.8H467.4L468.2 445.6H390ZM501.2 448.8H581.9L585.4 445.6H500.5ZM390 445.6H468.2L468.8 442.5H390ZM500.5 445.6H585.4L588.9 442.5H499.7ZM390 442.5H468.8L469.2 439.4H390ZM499.7 442.5H588.9L592.4 439.4H499ZM390 439.4H469.2L469.5 436.2H390ZM499 439.4H592.4L596 436.2H498ZM390 436.2H469.5L469.9 433.1H390ZM498 436.2H596L599.5 433.1H496.7ZM390 433.1H469.9L470.3 430.0H390ZM496.7 433.1H599.5L603 430.0H495.1ZM390 430.0H470.3L470.9 426.9H390ZM495.1 430.0H603L606.3 426.9H493.5ZM390 426.9H470.9L473.1 423.8H390ZM493.5 426.9H606.3L609.6 423.8H491.2ZM390 423.8H473.1L475.4 420.6H390ZM491.2 423.8H609.6L612.9 420.6H488.6ZM390 420.6H475.4L477.7 417.5H390ZM488.6 420.6H612.9L616.3 417.5H486ZM390 417.5H477.7L480.1 414.4H390ZM486 417.5H616.3L619.6 414.4H483.1ZM390 414.4H480.1L480.1 412.8H390ZM483.1 414.4H619.6L619.6 412.8H483.1ZM390 412.8H622.9L622.9 411.2H390ZM390 411.2H622.9L626.2 408.1H390ZM390 408.1H626.2L629.6 405.0H390ZM390 405.0H629.6L632.9 401.9H390ZM390 401.9H632.9L636.2 398.8H390ZM390 398.8H636.2L639.5 395.6H390ZM390 395.6H639.5L640 392.5H390ZM390 392.5H640L640 330.0H390Z" fill="black"/></mask>
<rect class="f1" x="390" y="330" width="250" height="250" fill-opacity="0.18" mask="url(#lrm3)"/>
<path class="f2" fill-opacity="0.2" d="M390 580.0H407.8L409.3 576.9H390ZM390 576.9H409.3L410.7 573.8H390ZM390 573.8H410.7L412.2 570.6H390ZM390 570.6H412.2L413.7 567.5H390ZM390 567.5H413.7L415.2 564.4H390ZM390 564.4H415.2L416.7 561.2H390ZM390 561.2H416.7L418.1 558.1H390ZM390 558.1H418.1L419.6 555.0H390ZM390 555.0H419.6L421.1 551.9H390ZM390 551.9H421.1L422.6 548.8H390ZM390 548.8H422.6L424.1 545.6H390ZM390 545.6H424.1L425.5 542.5H390ZM390 542.5H425.5L427 539.4H390ZM390 539.4H427L428.5 536.2H390ZM390 536.2H428.5L430 533.1H390ZM390 533.1H430L431.5 530.0H390ZM390 530.0H431.5L432.9 526.9H390ZM390 526.9H432.9L434.4 523.8H390ZM390 523.8H434.4L435.9 520.6H390ZM390 520.6H435.9L437.4 517.5H390ZM390 517.5H437.4L438.9 514.4H390ZM390 514.4H438.9L440.3 511.2H390ZM390 511.2H440.3L441.8 508.1H390ZM390 508.1H441.8L443.3 505.0H390ZM390 505.0H443.3L444.8 501.9H390ZM390 501.9H444.8L446.2 498.8H390ZM390 498.8H446.2L447.7 495.6H390ZM390 495.6H447.7L449.2 492.5H390ZM390 492.5H449.2L450.7 489.4H390ZM390 489.4H450.7L452.2 486.2H390ZM390 486.2H452.2L453.6 483.1H390ZM390 483.1H453.6L453.6 481.6H390ZM390 481.6H455.1L455.1 480.0H390ZM547.3 481.6H550.6L550.6 480.0H547.3ZM390 480.0H455.1L456.6 476.9H390ZM547.3 480.0H550.6L553.8 476.9H541.1ZM390 476.9H456.6L458.1 473.8H390ZM541.1 476.9H553.8L556.9 473.8H534.9ZM390 473.8H458.1L459.5 470.6H390ZM534.9 473.8H556.9L560 470.6H528.7ZM390 470.6H459.5L460.8 467.5H390ZM528.7 470.6H560L563.1 467.5H521.7ZM390 467.5H460.8L462.1 464.4H390ZM521.7 467.5H563.1L566.2 464.4H509.2ZM390 464.4H462.1L463.4 461.2H390ZM509.2 464.4H566.2L569.3 461.2H504.7ZM390 461.2H463.4L464.7 458.1H390ZM504.7 461.2H569.3L572.4 458.1H503.5ZM390 458.1H464.7L465.9 455.0H390ZM503.5 458.1H572.4L575.4 455.0H502.7ZM390 455.0H465.9L466.6 451.9H390ZM502.7 455.0H575.4L578.5 451.9H502ZM390 451.9H466.6L467.4 448.8H390ZM502 451.9H578.5L581.9 448.8H501.2ZM390 448.8H467.4L468.2 445.6H390ZM501.2 448.8H581.9L585.4 445.6H500.5ZM390 445.6H468.2L468.8 442.5H390ZM500.5 445.6H585.4L588.9 442.5H499.7ZM390 442.5H468.8L469.2 439.4H390ZM499.7 442.5H588.9L592.4 439.4H499ZM390 439.4H469.2L469.5 436.2H390ZM499 439.4H592.4L596 436.2H498ZM390 436.2H469.5L469.9 433.1H390ZM498 436.2H596L599.5 433.1H496.7ZM390 433.1H469.9L470.3 430.0H390ZM496.7 433.1H599.5L603 430.0H495.1ZM390 430.0H470.3L470.9 426.9H390ZM495.1 430.0H603L606.3 426.9H493.5ZM390 426.9H470.9L473.1 423.8H390ZM493.5 426.9H606.3L609.6 423.8H491.2ZM390 423.8H473.1L475.4 420.6H390ZM491.2 423.8H609.6L612.9 420.6H488.6ZM390 420.6H475.4L477.7 417.5H390ZM488.6 420.6H612.9L616.3 417.5H486ZM390 417.5H477.7L480.1 414.4H390ZM486 417.5H616.3L619.6 414.4H483.1ZM390 414.4H480.1L480.1 412.8H390ZM483.1 414.4H619.6L619.6 412.8H483.1ZM390 412.8H622.9L622.9 411.2H390ZM390 411.2H622.9L626.2 408.1H390ZM390 408.1H626.2L629.6 405.0H390ZM390 405.0H629.6L632.9 401.9H390ZM390 401.9H632.9L636.2 398.8H390ZM390 398.8H636.2L639.5 395.6H390ZM390 395.6H639.5L640 392.5H390ZM390 392.5H640L640 330.0H390Z"/>
<circle class="f1" cx="600.1" cy="461.9" r="2.9"/>
<rect class="f2" x="437.5" y="444.2" width="5.2" height="5.2"/>
<circle class="f1" cx="534.9" cy="500.3" r="2.9"/>
<rect class="f2" x="511.3" y="427.0" width="5.2" height="5.2"/>
<circle class="f1" cx="463.6" cy="425.5" r="2.9"/>
<rect class="f2" x="515.0" y="421.8" width="5.2" height="5.2"/>
<circle class="f1" cx="539.9" cy="482.5" r="2.9"/>
<rect class="f2" x="513.1" y="466.0" width="5.2" height="5.2"/>
<circle class="f1" cx="479.6" cy="440.8" r="2.9"/>
<rect class="f2" x="417.1" y="470.7" width="5.2" height="5.2"/>
<circle class="f1" cx="574.3" cy="471.7" r="2.9"/>
<rect class="f2" x="554.4" y="432.6" width="5.2" height="5.2"/>
<circle class="f1" cx="522.0" cy="466.9" r="2.9"/>
<rect class="f2" x="406.6" y="470.1" width="5.2" height="5.2"/>
<circle class="f1" cx="606.0" cy="453.1" r="2.9"/>
<rect class="f2" x="438.8" y="433.8" width="5.2" height="5.2"/>
<circle class="f1" cx="514.6" cy="492.0" r="2.9"/>
<rect class="f2" x="485.6" y="382.1" width="5.2" height="5.2"/>
<circle class="f1" cx="579.0" cy="509.2" r="2.9"/>
<rect class="f2" x="529.5" y="438.0" width="5.2" height="5.2"/>
<circle class="f1" cx="550.4" cy="527.2" r="2.9"/>
<rect class="f2" x="515.0" y="421.0" width="5.2" height="5.2"/>
<circle class="f1" cx="619.2" cy="475.1" r="2.9"/>
<rect class="f2" x="550.7" y="445.6" width="5.2" height="5.2"/>
<circle class="f1" cx="570.9" cy="494.6" r="2.9"/>
<rect class="f2" x="445.9" y="421.7" width="5.2" height="5.2"/>
<circle class="f1" cx="509.7" cy="476.2" r="2.9"/>
<rect class="f2" x="436.2" y="449.6" width="5.2" height="5.2"/>
<circle class="f1" cx="602.6" cy="474.6" r="2.9"/>
<rect class="f2" x="543.6" y="465.4" width="5.2" height="5.2"/>
<circle class="f1" cx="618.8" cy="491.5" r="2.9"/>
<rect class="f2" x="559.5" y="451.3" width="5.2" height="5.2"/>
<circle class="f1" cx="544.6" cy="487.3" r="2.9"/>
<rect class="f2" x="466.3" y="405.6" width="5.2" height="5.2"/>
<circle class="f1" cx="506.8" cy="506.6" r="2.9"/>
<rect class="f2" x="499.3" y="401.5" width="5.2" height="5.2"/>
<circle class="f1" cx="594.3" cy="488.8" r="2.9"/>
<rect class="f2" x="510.6" y="422.4" width="5.2" height="5.2"/>
<circle class="f1" cx="499.5" cy="461.9" r="2.9"/>
<rect class="f2" x="441.1" y="425.6" width="5.2" height="5.2"/>
<circle class="f1" cx="535.5" cy="484.5" r="2.9"/>
<rect class="f2" x="435.1" y="423.1" width="5.2" height="5.2"/>
<circle class="f1" cx="498.2" cy="497.7" r="2.9"/>
<rect class="f2" x="505.8" y="407.1" width="5.2" height="5.2"/>
<circle class="f1" cx="598.1" cy="487.4" r="2.9"/>
<rect class="f2" x="459.5" y="404.2" width="5.2" height="5.2"/>
<circle class="f1" cx="543.3" cy="506.2" r="2.9"/>
<rect class="f2" x="523.1" y="422.2" width="5.2" height="5.2"/>
<circle class="f1" cx="487.5" cy="430.2" r="2.9"/>
<rect class="f2" x="431.6" y="438.4" width="5.2" height="5.2"/>
<circle class="f1" cx="496.1" cy="460.2" r="2.9"/>
<rect class="f2" x="425.2" y="432.6" width="5.2" height="5.2"/>
<circle class="f1" cx="517.2" cy="489.7" r="2.9"/>
<rect class="f2" x="433.8" y="468.5" width="5.2" height="5.2"/>
<circle class="f1" cx="504.7" cy="483.9" r="2.9"/>
<rect class="f2" x="420.1" y="446.8" width="5.2" height="5.2"/>
<circle class="f1" cx="540.6" cy="479.2" r="2.9"/>
<rect class="f2" x="535.9" y="426.8" width="5.2" height="5.2"/>
<circle class="f1" cx="584.8" cy="483.3" r="2.9"/>
<rect class="f2" x="446.5" y="418.2" width="5.2" height="5.2"/>
<circle class="f1" cx="566.4" cy="475.9" r="2.9"/>
<rect class="f2" x="487.7" y="405.0" width="5.2" height="5.2"/>
<circle class="f1" cx="499.5" cy="509.0" r="2.9"/>
<rect class="f2" x="461.0" y="415.7" width="5.2" height="5.2"/>
<circle class="f1" cx="483.6" cy="459.1" r="2.9"/>
<rect class="f2" x="433.5" y="406.0" width="5.2" height="5.2"/>
<circle class="f1" cx="563.3" cy="507.6" r="2.9"/>
<rect class="f2" x="494.0" y="408.2" width="5.2" height="5.2"/>
<circle class="f1" cx="606.0" cy="483.8" r="2.9"/>
<rect class="f2" x="513.5" y="419.0" width="5.2" height="5.2"/>
<circle class="f1" cx="511.9" cy="483.3" r="2.9"/>
<rect class="f2" x="430.1" y="439.7" width="5.2" height="5.2"/>
<circle class="f1" cx="515.3" cy="491.7" r="2.9"/>
<rect class="f2" x="453.5" y="421.5" width="5.2" height="5.2"/>
<circle class="f1" cx="579.7" cy="471.9" r="2.9"/>
<rect class="f2" x="417.1" y="470.9" width="5.2" height="5.2"/>
<circle class="f1" cx="595.5" cy="458.4" r="2.9"/>
<rect class="f2" x="432.8" y="429.4" width="5.2" height="5.2"/>
<circle class="f1" cx="581.3" cy="468.1" r="2.9"/>
<rect class="f2" x="503.9" y="455.7" width="5.2" height="5.2"/>
<circle class="f1" cx="610.2" cy="475.4" r="2.9"/>
<rect class="f2" x="432.2" y="433.5" width="5.2" height="5.2"/>
<circle class="f1" cx="549.3" cy="492.2" r="2.9"/>
<rect class="f2" x="471.7" y="421.8" width="5.2" height="5.2"/>
<circle class="f1" cx="541.3" cy="510.9" r="2.9"/>
<rect class="f2" x="410.4" y="468.8" width="5.2" height="5.2"/>
<circle class="f1" cx="511.8" cy="496.0" r="2.9"/>
<rect class="f2" x="511.0" y="425.0" width="5.2" height="5.2"/>
<circle class="f1" cx="481.6" cy="416.3" r="2.9"/>
<rect class="f2" x="497.1" y="392.5" width="5.2" height="5.2"/>
<circle class="f1" cx="585.5" cy="480.2" r="2.9"/>
<rect class="f2" x="429.2" y="472.6" width="5.2" height="5.2"/>
<circle class="f1" cx="603.6" cy="459.0" r="2.9"/>
<rect class="f2" x="494.1" y="420.3" width="5.2" height="5.2"/>
<circle class="f1" cx="593.1" cy="462.4" r="2.9"/>
<rect class="f2" x="535.7" y="433.8" width="5.2" height="5.2"/>
<circle class="f1" cx="590.8" cy="484.2" r="2.9"/>
<rect class="f2" x="529.4" y="443.3" width="5.2" height="5.2"/>
<circle class="f1" cx="522.8" cy="499.8" r="2.9"/>
<rect class="f2" x="536.5" y="448.9" width="5.2" height="5.2"/>
<circle class="f1" cx="609.2" cy="461.9" r="2.9"/>
<rect class="f2" x="419.2" y="443.7" width="5.2" height="5.2"/>
<circle class="f1" cx="495.1" cy="468.4" r="2.9"/>
<rect class="f2" x="475.3" y="436.9" width="5.2" height="5.2"/>
<circle class="f1" cx="469.4" cy="480.5" r="2.9"/>
<rect class="f2" x="486.9" y="388.1" width="5.2" height="5.2"/>
<circle class="f1" cx="565.7" cy="498.2" r="2.9"/>
<rect class="f2" x="540.4" y="465.4" width="5.2" height="5.2"/>
<circle class="f1" cx="614.2" cy="472.8" r="2.9"/>
<rect class="f2" x="527.5" y="417.5" width="5.2" height="5.2"/>
<circle class="f1" cx="539.3" cy="489.9" r="2.9"/>
<rect class="f2" x="536.5" y="461.7" width="5.2" height="5.2"/>
<circle class="f1" cx="473.1" cy="444.6" r="2.9"/>
<rect class="f2" x="553.1" y="436.6" width="5.2" height="5.2"/>
<circle class="f1" cx="531.2" cy="484.0" r="2.9"/>
<rect class="f2" x="429.4" y="444.0" width="5.2" height="5.2"/>
<circle class="f1" cx="592.4" cy="455.9" r="2.9"/>
<rect class="f2" x="504.8" y="414.3" width="5.2" height="5.2"/>
<circle class="f1" cx="536.8" cy="509.9" r="2.9"/>
<rect class="f2" x="453.8" y="427.4" width="5.2" height="5.2"/>
<circle class="f1" cx="622.8" cy="470.9" r="2.9"/>
<rect class="f2" x="492.4" y="391.1" width="5.2" height="5.2"/>
<circle class="f1" cx="608.2" cy="470.6" r="2.9"/>
<rect class="f2" x="507.3" y="413.1" width="5.2" height="5.2"/>
<circle class="f1" cx="561.7" cy="490.1" r="2.9"/>
<rect class="f2" x="450.2" y="410.5" width="5.2" height="5.2"/>
<circle class="f1" cx="549.2" cy="507.7" r="2.9"/>
<rect class="f2" x="443.5" y="402.5" width="5.2" height="5.2"/>
<circle class="f1" cx="600.6" cy="494.5" r="2.9"/>
<rect class="f2" x="537.7" y="451.3" width="5.2" height="5.2"/>
<circle class="f1" cx="493.3" cy="438.3" r="2.9"/>
<rect class="f2" x="520.5" y="444.5" width="5.2" height="5.2"/>
<circle class="f1" cx="490.9" cy="475.6" r="2.9"/>
<rect class="f2" x="510.3" y="414.9" width="5.2" height="5.2"/>
<circle class="f1" cx="488.2" cy="443.5" r="2.9"/>
<rect class="f2" x="514.9" y="428.9" width="5.2" height="5.2"/>
<circle class="f1" cx="582.4" cy="518.4" r="2.9"/>
<rect class="f2" x="426.4" y="437.4" width="5.2" height="5.2"/>
<circle class="f1" cx="509.1" cy="484.8" r="2.9"/>
<rect class="f2" x="502.5" y="395.6" width="5.2" height="5.2"/>
<circle class="f1" cx="536.7" cy="496.9" r="2.9"/>
<rect class="f2" x="472.7" y="404.9" width="5.2" height="5.2"/>
<circle class="f1" cx="611.4" cy="493.3" r="2.9"/>
<rect class="f2" x="411.6" y="446.0" width="5.2" height="5.2"/>
<circle class="f1" cx="533.8" cy="497.9" r="2.9"/>
<rect class="f2" x="453.1" y="431.5" width="5.2" height="5.2"/>
<circle class="f1" cx="519.1" cy="508.6" r="2.9"/>
<rect class="f2" x="432.2" y="441.3" width="5.2" height="5.2"/>
<circle class="f1" cx="491.4" cy="480.1" r="2.9"/>
<rect class="f2" x="446.4" y="456.0" width="5.2" height="5.2"/>
<circle class="f1" cx="539.7" cy="488.5" r="2.9"/>
<rect class="f2" x="435.2" y="398.4" width="5.2" height="5.2"/>
<circle class="f1" cx="555.9" cy="500.4" r="2.9"/>
<rect class="f2" x="519.7" y="393.9" width="5.2" height="5.2"/>
<circle class="f1" cx="553.3" cy="495.4" r="2.9"/>
<rect class="f2" x="546.0" y="477.7" width="5.2" height="5.2"/>
<circle class="f1" cx="473.3" cy="429.2" r="2.9"/>
<rect class="f2" x="485.5" y="399.5" width="5.2" height="5.2"/>
<circle class="f1" cx="549.7" cy="508.5" r="2.9"/>
<rect class="f2" x="431.3" y="448.0" width="5.2" height="5.2"/>
</svg>
<figcaption>Four models trained on the same 160 points, with accuracy on 20,000 fresh ones. The dots do not change; the assumption does. A linear model can only cut once. A tree cuts parallel to the axes, which is a poor match here and an excellent one for a table where each column means something. The kernel measures distance to the training points. The network builds its boundary out of the units it has learned.</figcaption>
</figure>

Deep learning takes the last panel further. Instead of measuring similarity in the space the data arrived in, it learns a new space, layer by layer, in which a simple cut is enough. That pays off when the raw inputs (pixels, characters, audio samples) mean little one at a time. When each column already means something, there is less to learn and simpler models are hard to beat.

## The four pages

| Read | To be able to |
|------|---------------|
| 1. [Machine Learning Foundations](ml-foundations.html) | Say why fitting a finite sample can work on new data, diagnose under- and overfitting, and choose an optimizer |
| 2. [Core ML Algorithms](core-ml-algorithms.html) | Solve most tabular problems with linear models, trees and boosting, and evaluate the result honestly |
| 3. [Deep Learning Theory](deep-learning-theory.html) | Compute a gradient by backpropagation, keep a deep network trainable, and know which questions are still open |
| 4. [Deep Learning Architectures](deep-learning-architectures.html) | Choose among convolutional, recurrent, attention and state-space models from the structure of the data |

Each page stands alone. Page 2 needs only page 1, and for many problems the track ends there. Pages 3 and 4 can be read in either order: read 4 first if you want to see the machines before the reasons they work. [Loss Functions](loss-functions.html) covers what all of these models are trained to minimize.

## Choosing between classical ML and deep learning

Look first at the structure of the input, and only then at the amount of data.

| Data | First choice | Why |
|------|--------------|-----|
| A table with meaningful columns | Gradient-boosted trees, or a tabular foundation model | Trees use per-column thresholds and interactions directly. Pretrained tabular models such as TabPFN predict in one forward pass; [TabPFN-3](https://arxiv.org/abs/2605.13986) (May 2026) reports beating tuned boosting on up to a million rows, by its authors' own benchmarks |
| Images, video | Pretrained CNN or Vision Transformer, fine-tuned | Convolution and patches exploit spatial structure |
| Text, code | Pretrained language model | Pretraining supplies most of the knowledge |
| Audio, long signals | Pretrained Transformer or state-space model | The representation has to be learned from the raw signal |
| Short time series with useful covariates | Boosted trees on engineered features | It is a table in disguise |
| Image and text together | Contrastive or multimodal pretrained model | A shared embedding space gives search and zero-shot labels |

For unstructured data the realistic alternative to a classical model is almost never a network trained from scratch. It is a pretrained one, prompted or [fine-tuned](fine-tuning.html).

> **Start with the baseline anyway.** A logistic regression or a boosted ensemble takes minutes, exposes leaks and labelling errors, and tells you what the expensive model has to beat.
{: .tip }

## Topic index

**Learning from data**
: [Empirical risk](ml-foundations.html#the-learning-problem), [bias and variance](ml-foundations.html#biasvariance-decomposition), [PAC, VC and Rademacher bounds](ml-foundations.html#generalization-theory), [validation](ml-foundations.html#model-selection-and-validation), [common evaluation mistakes](core-ml-algorithms.html#evaluation-and-common-pitfalls)

**Optimization**
: [Gradient descent, SGD, Adam](ml-foundations.html#optimization), [backpropagation](deep-learning-theory.html#backpropagation), [loss landscapes and the edge of stability](deep-learning-theory.html#the-optimization-landscape)

**Classical models**
: [Ensembles](core-ml-algorithms.html#ensemble-methods-the-big-idea), [random forests](core-ml-algorithms.html#random-forests), [gradient boosting](core-ml-algorithms.html#gradient-boosting), [support vector machines](core-ml-algorithms.html#support-vector-machines), [the kernel trick](ml-foundations.html#the-kernel-trick-making-linear-methods-powerful), [Gaussian processes](ml-foundations.html#gaussian-processes), [variational inference](ml-foundations.html#variational-inference)

**Theory of deep networks**
: [Universal approximation and depth](deep-learning-theory.html#universal-approximation), [initialization, normalization, residuals](deep-learning-theory.html#signal-propagation-initialization-normalization-and-residuals), [neural tangent kernel and feature learning](deep-learning-theory.html#training-dynamics-lazy-and-feature-learning-regimes), [double descent and grokking](deep-learning-theory.html#double-descent-benign-overfitting-and-grokking), [scaling laws](../../llm/pretraining-and-scaling.html#scaling-laws)

**Architectures**
: [Convolutional](deep-learning-architectures.html#convolutional-neural-networks), [recurrent](deep-learning-architectures.html#recurrent-networks), [Transformer](deep-learning-architectures.html#attention-and-the-transformer), [mixture of experts](deep-learning-architectures.html#mixture-of-experts), [Vision Transformer](deep-learning-architectures.html#vision-transformers), [CLIP and multimodal models](deep-learning-architectures.html#contrastive-imagetext-models-and-multimodal-llms), [Mamba, linear attention and hybrids](deep-learning-architectures.html#beyond-transformers-subquadratic-sequence-models)

## See also

- [Fine-Tuning & Transfer Learning](fine-tuning.html): adapting a pretrained model instead of training one
- [Generative Models](generative-models.html): diffusion, GANs, VAEs and autoregressive generation
- [Reinforcement Learning](reinforcement-learning.html): learning from reward instead of labels
- [Inside the Transformer](../../llm/transformer-internals.html): one current language model taken apart, number by number
