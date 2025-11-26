import torch
from rag_fm_he.models import ImageEncoder, GeneEncoder, CLIPAligner, HEVAE, GeneConditionedDiT


def run_demo():
    device = torch.device('cpu')
    image_encoder = ImageEncoder().to(device)
    gene_encoder = GeneEncoder().to(device)
    aligner = CLIPAligner(image_encoder, gene_encoder).to(device)
    vae = HEVAE().to(device)
    flow = GeneConditionedDiT(4, (16, 16)).to(device)

    # dummy data
    images = torch.rand(2, 3, 224, 224).to(device)
    gene_expr = torch.randn(2, 30, 100).to(device)

    batch = {"he_image": images, "gene_expr": gene_expr, "coords": torch.rand(2, 30, 2)}
    e_img, e_gene = aligner(batch)
    print("Embeddings:", e_img.shape, e_gene.shape)

    # VAE
    z = vae.encode(torch.randn(2, 3, 64, 64))
    x_rec = vae.decode(z)
    print("VAE recon shape:", x_rec.shape)

    # DiT
    zt = torch.randn(2, 4, 16, 16)
    t = torch.rand(2)
    c_spatial = torch.randn(2, 32, 768)
    v = flow(zt, t, e_gene, c_spatial)
    print("v shape:", v.shape)

    # demo dataset usage with feature extractor (if available)
    try:
        from rag_fm_he.data.dataset import HEPatchGeneDataset
        from rag_fm_he.config import get_default_config
        cfg = get_default_config().parse_args([])
        ds = HEPatchGeneDataset(dataset_root="/tmp", feature_extractor_name=cfg.feature_extractor_name)
        if len(ds) > 0:
            s = ds[0]
            img = s["he_image"].unsqueeze(0).to(device)
            e = image_encoder(img)
            print('Dataset sample embedding shape:', e.shape)
    except Exception:
        pass


if __name__ == '__main__':
    run_demo()
