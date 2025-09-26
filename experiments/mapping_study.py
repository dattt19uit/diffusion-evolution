import torch
import matplotlib.pyplot as plt
from diffevo import DDIMSchedulerCosine, BayesianGenerator
from diffevo.examples import himmelblau
from diffevo.fitnessmapping import Identity, Power, Energy

def run_de(mapping_fn, steps=25, pop_size=512, noise=0.1):
    # Khởi tạo quần thể ngẫu nhiên 2D
    x = torch.randn(pop_size, 2)

    # Scheduler cosine (giống paper)
    scheduler = DDIMSchedulerCosine(num_step=steps)

    # Lưu fitness trung bình mỗi step
    fitness_trace = []

    for t, alpha in scheduler:
        fitness = himmelblau(x)   # fitness hàm Himmelblau
        fitness_mapped = mapping_fn(fitness)  # áp dụng mapping
        generator = BayesianGenerator(x, fitness_mapped, alpha)
        x = generator(noise=noise)  # sinh quần thể mới
        fitness_trace.append(fitness.mean().item())

    return fitness_trace, x

if __name__ == "__main__":
    steps = 25
    mappings = {
        "Identity": Identity(),
        "Power": Power(power=3),
        "Energy": Energy(temperature=1.0),
    }

    results = {}
    for name, fn in mappings.items():
        print(f"Running with {name} mapping...")
        fitness_trace, final_pop = run_de(fn, steps=steps)
        results[name] = fitness_trace

    # Vẽ kết quả
    for name, trace in results.items():
        plt.plot(range(steps), trace, label=name)

    plt.xlabel("Step")
    plt.ylabel("Mean fitness")
    plt.title("Mapping functions comparison on Himmelblau")
    plt.legend()
    plt.show()
