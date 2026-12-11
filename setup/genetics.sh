#!/usr/bin/bash

#plink 1.9 and plink 2 (QC, merging, PCA, association), UCSC liftOver with the hg18 -> hg19 chain (ADNI1 array), Java 21 with Beagle 5.5 and conform-gt (imputation)

cd ${ENVNAME}/bin

wget https://s3.amazonaws.com/plink1-assets/plink_linux_x86_64_latest.zip
unzip -o plink_linux_x86_64_latest.zip plink
rm -rf plink_linux_x86_64_latest.zip

wget https://s3.amazonaws.com/plink2-assets/plink2_linux_x86_64_latest.zip
unzip -o plink2_linux_x86_64_latest.zip plink2
rm -rf plink2_linux_x86_64_latest.zip

wget https://hgdownload.soe.ucsc.edu/admin/exe/linux.x86_64/liftOver
chmod +x liftOver
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg18/liftOver/hg18ToHg19.over.chain.gz

wget -O jre21.tar.gz https://api.adoptium.net/v3/binary/latest/21/ga/linux/x64/jre/hotspot/normal/eclipse
mkdir -p jre21
tar -xzf jre21.tar.gz -C jre21 --strip-components=1
rm -rf jre21.tar.gz

wget https://faculty.washington.edu/browning/beagle/beagle.27Feb25.75f.jar
wget https://faculty.washington.edu/browning/conform-gt/conform-gt.24May16.cee.jar
