#column maps of public summary-statistics formats (keys: chr, pos, ea, oa, eaf, beta, se, p or nlp, n, marker)

GWAS_CATALOG=dict(chr="chromosome", pos="base_pair_location", ea="effect_allele", oa="other_allele", eaf="effect_allele_frequency", beta="beta", se="standard_error", p="p_value", n="n")

GWAS_CATALOG_MAGIC=dict(chr="chromosome", pos="base_pair_location", ea="effect_allele", oa="other_allele", eaf="effect_allele_frequency", beta="beta", se="standard_error", p="p_value", n="sample_size")

GLGC=dict(chr="CHROM", pos="POS_b37", ea="ALT", oa="REF", eaf="POOLED_ALT_AF", beta="EFFECT_SIZE", se="SE", nlp="pvalue_neg_log10")

GSCAN=dict(chr="CHROM", pos="POS", ea="ALT", oa="REF", eaf="AF", beta="BETA", se="SE", p="PVALUE")

ICBP=dict(marker="MarkerName", ea="Allele1", oa="Allele2", eaf="Freq1", beta="Effect", se="StdErr", p="P", n="TotalSampleSize")

def bolt_lmm(beta, se, p):
	return dict(chr="CHR", pos="BP", ea="ALLELE1", oa="ALLELE0", eaf="A1FREQ", beta=beta, se=se, p=p)

#complete files (read in chunks): name -> (file, sep, columns, convert to per SD)
FULL={
	"LDL_cholesterol": ("ldl_graham2021_eur.gz", "\t", dict(GLGC), False),
	"BMI": ("bmi_yengo2018.txt.gz", "\t", dict(chr="CHR", pos="POS", ea="Tested_Allele", oa="Other_Allele", eaf="Freq_Tested_Allele_in_HRS", beta="BETA", se="SE", p="P"), False),
	"Systolic_BP": ("sbp_evangelou2018.txt.gz", " ", dict(ICBP), True),
	"Type2_diabetes": ("t2d_xue2018_b37.tsv.gz", "\t", dict(chr="chromosome", pos="base_pair_location", ea="effect_allele", oa="other_allele", eaf="effect_allele_frequency", beta="beta", se="standard_error", p="p_value"), False),
	"Education": ("ea_loh2018_b37.tsv.gz", "\t", dict(GWAS_CATALOG), True),
}

FULL_FAMILY={"LDL_cholesterol": "lipids", "BMI": "adiposity", "Systolic_BP": "blood pressure", "Type2_diabetes": "glycaemia", "Education": "cognition and personality"}

#pre-filtered files (p<1e-5): name -> (family, file stem, sep, columns, convert to per SD, constant n or None)
SCREEN={
	"HDL_cholesterol": ("lipids", "hdl", "\t", GLGC, False, None),
	"Triglycerides": ("lipids", "tg", "\t", GLGC, False, None),
	"Diastolic_BP": ("blood pressure", "dbp", " ", ICBP, True, None),
	"HbA1c": ("glycaemia", "hba1c", "\t", GWAS_CATALOG_MAGIC, True, None),
	"Fasting_glucose": ("glycaemia", "fasting_glucose", "\t", GWAS_CATALOG_MAGIC, True, None),
	"Waist_hip_ratio": ("adiposity", "whr", "\t", GWAS_CATALOG, True, None),
	"Smoking_initiation": ("lifestyle", "smoking_init", "\t", GSCAN, False, None),
	"Cigarettes_per_day": ("lifestyle", "cigs_per_day", "\t", GSCAN, False, None),
	"Drinks_per_week": ("lifestyle", "drinks_per_week", "\t", GSCAN, False, None),
	"Sleep_duration": ("lifestyle", "sleep_duration", "\t", bolt_lmm("BETA_SLEEPDURATION", "SE_SLEEPDURATION", "P_SLEEPDURATION"), True, 446118),
	"Physical_activity_MVPA": ("lifestyle", "mvpa", "\t", bolt_lmm("BETA", "SE", "P_BOLT_LMM_INF"), True, 377234),
	"Chronotype_morning": ("lifestyle", "chronotype", "\t", GWAS_CATALOG, True, None),
	"Intelligence": ("cognition and personality", "intelligence", "\t", dict(chr="chromosome", pos="base_pair_location", ea="effect_allele", oa="other_allele", eaf="eaf_ref", beta="beta", se="standard_error", p="p_value"), False, None),
	"Neuroticism": ("cognition and personality", "neuroticism", "\t", GWAS_CATALOG, True, None),
	"C_reactive_protein": ("inflammation and immunity", "crp", "\t", dict(chr="chromosome", pos="base_pair_location", ea="effect_allele", oa="other_allele", beta="beta", se="standard_error", p="p_value"), False, None),
	"White_cell_count": ("inflammation and immunity", "wbc", "\t", GWAS_CATALOG, True, None),
	"Lymphocyte_count": ("inflammation and immunity", "lymphocyte", "\t", GWAS_CATALOG, True, None),
	"Monocyte_count": ("inflammation and immunity", "monocyte", "\t", GWAS_CATALOG, True, None),
	"Kidney_function_eGFR": ("organ function", "egfr", " ", dict(chr="Chr", pos="Pos_b37", ea="Allele1", oa="Allele2", eaf="Freq1", beta="Effect", se="StdErr", p="P-value", n="n_total_sum"), True, None),
	"Lung_function_FVC": ("organ function", "fvc", "\t", GWAS_CATALOG, True, None),
	"Heel_bone_density": ("organ function", "heel_bmd", "\t", GWAS_CATALOG, True, None),
	"Hypothyroidism": ("disease", "hypothyroidism", "\t", GWAS_CATALOG, True, None),
	"Asthma": ("disease", "asthma", "\t", GWAS_CATALOG, True, None),
	"Cardiovascular_disease": ("disease", "cvd", "\t", GWAS_CATALOG, True, None),
	"Height": ("calibration", "height", "\t", GWAS_CATALOG, True, None),
	"Hair_colour": ("calibration", "hair_colour", "\t", GWAS_CATALOG, True, None),
	"Tanning": ("calibration", "tanning", "\t", GWAS_CATALOG, True, None),
}

#traits with no expected effect on the outcomes (pre-filtered files, GWAS Catalog format, per SD)
NULL={
	"Sunburns": "sunburns", "Skin_pigmentation": "skin_pigmentation", "Hair_dark_brown": "hair_dark_brown", "Hair_blond": "hair_blond",
	"Balding_type1": "balding1", "Balding_type4": "balding4", "Eczema": "eczema", "Dermatologic_disease": "dermatologic",
	"Mean_platelet_volume": "mpv", "Platelet_distribution_width": "pdw", "Mean_corpuscular_haemoglobin": "mch",
	"Red_cell_distribution_width": "rdw", "Mean_sphered_cell_volume": "mscv", "Reticulocyte_count": "reticulocyte",
}

#modifiable dementia risk factors (Lancet commission) not in SCREEN, same tuple layout as SCREEN
LANCET_EXTRA={
	"Depression": ("lancet", "depression", " ", dict(chr="chr", pos="pos", ea="A1", oa="A2", eaf="AlleleFreq", beta="Beta", se="StandardError", p="P"), True, 322580),
	"Loneliness": ("lancet", "loneliness", "\t", dict(chr="chr", pos="bpos", ea="a1", oa="a2", eaf="freq", beta="mtag_beta", se="mtag_se", p="mtag_pval"), False, None),
}

#factor -> exposure; Hearing_loss is read by rsID, Cataract from odds ratios
LANCET=[("less education", "Education"), ("hearing loss", "Hearing_loss"), ("hypertension", "Systolic_BP"), ("smoking", "Smoking_initiation"), ("obesity", "BMI"),
		("depression", "Depression"), ("physical inactivity", "Physical_activity_MVPA"), ("diabetes", "Type2_diabetes"), ("excessive alcohol", "Drinks_per_week"),
		("social isolation", "Loneliness"), ("vision loss", "Cataract"), ("high LDL cholesterol", "LDL_cholesterol")]

def prefiltered(name):
	"""(family, file stem, sep, columns, per SD, constant n) of a pre-filtered exposure."""
	if(name in SCREEN):
		return SCREEN[name]
	if(name in NULL):
		return ("null", NULL[name], "\t", GWAS_CATALOG, True, None)
	return LANCET_EXTRA[name]
