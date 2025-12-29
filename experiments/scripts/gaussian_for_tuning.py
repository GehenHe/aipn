import matplotlib.pyplot as plt
import help_api
import help_analysis_api as ha_api
import numpy as np
import os
from scipy.optimize import curve_fit
def gas_fit_program(pn_tot,script_output_path,show=False):

    def gaussian(x,sigma,a,u):
        global pn
        return np.exp(-np.square(x - u) / (2 * np.square(sigma))) * a
    sigmas = []
    sim_figs = help_api.make_dir(script_output_path,'gas_sim')
    non_log_r2 = []
    for col in pn_tot.columns:
        plt.figure()
        pn = int(col)
        y =  np.array(pn_tot[col].values.tolist())
        x=[1]
        x.extend([i for i in range(2,31,2)])
        x = np.array(x)
        b_min = [0,0,pn-1]
        b_max = [18,1,pn+1]
        bounds = (b_min,b_max)
        p1,_ = curve_fit(gaussian,xdata=x,ydata=y,bounds=bounds)
        sigmas.append((pn,p1[0]))
        y_pre = gaussian(x,sigma=p1[0],a=p1[1],u=p1[2])
        plt.scatter(x,y,marker='*')
        plt.plot(x,y_pre,c='red')
        non_log_r2.append(ha_api.getIndexes(y_pre,y)[-1])
        plt.savefig(os.path.join(sim_figs,str(pn)+'.png'),facecolor='white', dpi=300)
        plt.savefig(os.path.join(sim_figs,str(pn)+'.eps'),format='eps',facecolor='white', dpi=300)

        if show:
            plt.show()
        plt.close()
    plt.figure(dpi=300)
    x_pn = [x[0] for x in sigmas]
    sigma_pn = [x[1] for x in sigmas]
    plt.plot(x_pn, sigma_pn)
    plt.savefig(os.path.join(script_output_path, 'all_sigmas' + '.png'),facecolor='white', dpi=300)
    if show:
        plt.show()
    plt.close()
    x_da = x_pn.copy()
    ori_sig = sigma_pn.copy()
    def gaussian(x,sigma,a,u):
        global pnx
        return np.exp(-np.square(x - u) / (2 * np.square(sigma))) * a
    sigmas = []
    sim_figs = help_api.make_dir(script_output_path,'log_gas_sim')
    log_r2 = []
    for col in pn_tot.columns:
        plt.figure()
        pnx = int(int(col)/2)
        y =  np.array(pn_tot[col].values.tolist())
        x=[1]
        x.extend([i for i in range(2,31,2)])
        x = np.array(x)
        x = np.log2(x)
        pnx = x[pnx]
        b_min = [0,0,pnx-2]
        b_max = [4,1,pnx+2]
        bounds = (b_min,b_max)
        p1,kt = curve_fit(gaussian,xdata=x,ydata=y,bounds=bounds)
        sigmas.append((pnx,p1[0]))
        y_pre = gaussian(x,sigma=p1[0],a=p1[1],u=p1[2])
        plt.scatter(x,y,marker='*')
        plt.plot(x,y_pre,c='red')
        log_r2.append(ha_api.getIndexes(y_pre,y)[-1])
        plt.xticks([0, 1, 2, 3, 4, 5], [0, 2, 4, 8, 16, 32])
        plt.legend()
        plt.savefig(os.path.join(sim_figs,str(col)+'.png'),facecolor='white', dpi=300)
        plt.savefig(os.path.join(sim_figs,str(col)+'.eps'),format='eps',facecolor='white', dpi=300)
        if show:
            plt.show()
        plt.close()
    plt.figure()
    x=[1]
    x.extend([i for i in range(2,31,2)])
    x_pn = [x[0] for x in sigmas]
    sigma_pn = [x[1] for x in sigmas]
    plt.plot(x_pn, sigma_pn)
    plt.savefig(os.path.join(script_output_path, 'all_sigmas' + '.png'),facecolor='white', dpi=300)
    if show:
        plt.show()
    plt.close()

### compare before and after log
    x_da = np.array(x_da)
    ori_sig = np.array(ori_sig)
    sigma_pn = np.array(sigma_pn)

    def linear_func(x, a, b):
        return x * a + b
    plt.figure()
    ab, _ = curve_fit(linear_func, x_da, ori_sig)
    y_pre_sigma = linear_func(x_da, ab[0], ab[1])
    plt.scatter(x_da, ori_sig)
    rs = ha_api.getIndexes(y_pre_sigma, ori_sig)[-1]
    # plt.plot(x_da,y_pre_sigma,label='before-log:'+str(ab[0])[:4]+'*x+'+str(ab[1])[:4]+' rs='+str(rs)[:5])
    plt.plot(x_da, y_pre_sigma, label='before-log:' + str(ab[0])[:4] + '*x+' + str(ab[1])[:4])

    ab, _ = curve_fit(linear_func, x_da, sigma_pn)
    y_pre_sigma = linear_func(x_da, ab[0], ab[1])
    plt.scatter(x_da, sigma_pn)
    rs = ha_api.getIndexes(y_pre_sigma, sigma_pn)[-1]
    # plt.plot(x_da,y_pre_sigma,label='after-log:'+str(ab[0])[:6]+'*x+'+str(ab[1])[:4]+' rs='+str(rs)[:5])
    plt.plot(x_da, y_pre_sigma, label='after-log:' + str(ab[0])[:6] + '*x+' + str(ab[1])[:4])
    plt.title('sigma of gaussian fit')
    plt.legend()
    plt.savefig(os.path.join(script_output_path, 'sigma of gaussian fit' + '.png'),facecolor='white', dpi=300)
    if show:
        plt.show()
    plt.close()
    plt.figure(dpi=300)
    plt.title('goodness of fit')
    non_log_r2 = np.array(non_log_r2)
    log_r2 = np.array(log_r2)
    plt.plot(non_log_r2,label='without_log')
    plt.plot(log_r2,label='with_log')
    plt.legend()
    plt.savefig(os.path.join(script_output_path, 'goodness of fit' + '.png'),facecolor='white', dpi=300)
    if show:
        plt.show()
    plt.close()
    from scipy.stats import f_oneway
    print(f_oneway(non_log_r2, log_r2))

    plt.figure(dpi=300)
    plt.xticks([1, 2], labels=['Linear', 'Log'])
    plt.bar(1, non_log_r2.mean(), width=0.2, color='gray')
    plt.bar(2, log_r2.mean(), width=0.2, color='gray')
    # plt.errorbar(1,non_log_r2.mean(),non_log_r2.std()/np.sqrt(non_log_r2.shape[0]))
    plt.errorbar(1, non_log_r2.mean(), non_log_r2.std(), fmt='o', ecolor='r', color='b', elinewidth=1, capsize=5)
    # plt.errorbar(2,log_r2.mean(),log_r2.std()/np.sqrt(log_r2.shape[0]))
    plt.errorbar(2, log_r2.mean(), log_r2.std(), fmt='o', ecolor='r', color='b', elinewidth=1, capsize=5)
    plt.plot([0, 3], [non_log_r2.mean() for i in range(2)], linestyle='--')
    plt.xlim(0, 10)
    plt.legend()
    plt.savefig(os.path.join(script_output_path, 'fit_compare' + '.png'),facecolor='white', dpi=300)
    if show:
        plt.show()
    plt.close()