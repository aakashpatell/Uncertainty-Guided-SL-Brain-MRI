import re
import matplotlib.pyplot as plt

def plot_loss_from_log(log_path, output_image_path="loss_curve.png"):
    # Regex to capture the loss value. Example match: loss=1.1463
    loss_pattern = re.compile(r"loss=([0-9.]+)")
    
    losses = []
    
    try:
        with open(log_path, 'r', encoding='utf-8') as f:
            for line in f:
                # Find all occurrences of loss= in the line (tqdm can overwrite lines in logs)
                matches = loss_pattern.findall(line)
                for match in matches:
                    losses.append(float(match))
                    
        if not losses:
            print("No loss values found in the log file. Check the regex pattern.")
            return

        # Simple moving average to smooth the curve for large datasets
        window_size = 2000
        smoothed_losses = []
        for i in range(len(losses)):
            if i < window_size:
                smoothed_losses.append(sum(losses[:i+1]) / (i+1))
            else:
                smoothed_losses.append(sum(losses[i-window_size+1:i+1]) / window_size)

        # Plotting
        plt.figure(figsize=(10, 6))
        
        # We process thousands of tqdm iterations. We'll plot against the raw count.
        interactions_x = range(len(losses))
        
        # Subsample raw loss so it doesn't render 100k+ dots (makes it look less messy/dense)
        plt.plot(interactions_x[::50], losses[::50], alpha=0.15, color='blue', label='Raw Loss')
        plt.plot(interactions_x, smoothed_losses, alpha=1.0, color='red', linewidth=2, label='Smoothed Loss Trend')
        
        plt.title('Training Loss Over Iterations')
        plt.xlabel('Iterations')
        plt.ylabel('MSE Loss')
        
        # Format X-axis to show 10k, 20k, etc., instead of dense long numbers causing overlap
        from matplotlib.ticker import FuncFormatter
        def thousand_formatter(x, pos):
            return f'{int(x/1000)}k' if x >= 1000 else str(int(x))
        plt.gca().xaxis.set_major_formatter(FuncFormatter(thousand_formatter))
        plt.gca().xaxis.set_major_locator(plt.MaxNLocator(integer=True, prune='both', nbins=8))
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # Save the figure
        plt.savefig(output_image_path, dpi=300)
        print(f"Loss curve successfully saved to: {output_image_path}")
        plt.close()
        
    except FileNotFoundError:
        print(f"Log file not found at: {log_path}")

if __name__ == "__main__":
    plot_loss_from_log("train.log")